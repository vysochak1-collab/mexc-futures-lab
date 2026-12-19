"""tools/analyze_v281.py: розмір ризику (порт RiskManager.kt), cooldown, фандинг у R і портфельні правила застосунку — на синтетичних угодах."""
import numpy as np
import pandas as pd
import pytest

H = 3_600_000                                                # година в мс
T0 = int(pd.Timestamp('2025-03-03 10:00', tz='UTC').timestamp() * 1000)   # понеділок, 12:00 за Києвом


def trade(i, t, sym=None, engine='S1_SHORT', R=-1.0, hold_h=2.0, filled=True, rank=1.0, sl=0.02, turn=5e6, be_h=0.0, direction='SHORT'):
    """Один рядок формату реплею застосунку; t — час сигналу (мс)."""
    fill = t + 30 * 60_000
    return dict(sigTime=t, sym=sym or f'C{i}USDT', engine=engine, rank=rank, filled=filled, fillTime=fill if filled else 0,
                exitTime=int(fill + hold_h * H) if filled else t + H, beTime=int(fill + be_h * H) if be_h else 0, Rnet=R, R=R, slPct=sl,
                turn24=turn, year=pd.Timestamp(t, unit='ms', tz='UTC').year, pyr=False, dir=direction)


def frame(rows):
    return pd.DataFrame(rows)


NO_GUARDS = dict(sleep_guard=False, dcap=False, guard_on=False)


# ------------------------------------------------------------------ risk_usdt
def test_risk_usdt_plain(A):
    # база 2.5% × коефіцієнт S1 1.15 = 2.875% від 1000 при стопі 2%: плече й маржа в межах, обмежень немає
    assert A.risk_usdt(1000, 0.02, 'S1_SHORT', 1.0, 1.0) == pytest.approx(28.75)


def test_risk_usdt_brake_and_guard_scale_linearly(A):
    full = A.risk_usdt(1000, 0.02, 'S1_SHORT', 1.0, 1.0)
    assert A.risk_usdt(1000, 0.02, 'S1_SHORT', 0.5, 1.0) == pytest.approx(full / 2)
    assert A.risk_usdt(1000, 0.02, 'S1_SHORT', 0.75, 0.5) == pytest.approx(full * 0.375)


def test_risk_usdt_target_is_clamped(A, monkeypatch):
    monkeypatch.setitem(A.ASYM, 'X', 10.0)
    assert A.risk_usdt(1000, 0.02, 'X', 1.0, 1.0, base=5.0) == pytest.approx(45.0)     # стеля 4.5% від депозиту
    monkeypatch.setitem(A.ASYM, 'Y', 0.01)
    assert A.risk_usdt(1000, 0.02, 'Y', 0.5, 0.5, base=0.25) == pytest.approx(2.5)     # підлога 0.25% від депозиту


def test_risk_usdt_margin_cap_reduces_risk(A):
    # дуже малий стоп 0.5% і великий ризик: потрібна маржа перевищує 30% депозиту навіть на максимальному плечі → ризик урізається
    r = A.risk_usdt(1000, 0.005, 'S1_SHORT', 1.0, 1.0, base=5.0, maxlev=5)
    assert r < 45.0                                                                      # без обмеження було б 4.5% від депозиту
    assert r == pytest.approx(300 * 5 * 0.008, rel=1e-9)                                # маржа 300 × плече 5 × (стоп+комісії, не менше 0.8%)


# ------------------------------------------------------------------ dedupe (hasRecentSignal застосунку)
def test_dedupe_cooldown(A):
    rows = [trade(0, T0, sym='AAAUSDT'),                                   # вихід через 2.5 год після сигналу
            trade(1, T0 + 5 * H, sym='AAAUSDT'),                          # у межах 8 год після виходу → відкидається
            trade(2, T0 + 12 * H, sym='AAAUSDT'),                         # після cooldown → залишається
            trade(3, T0 + H, sym='BBBUSDT')]
    out = A.dedupe(frame(rows))
    assert sorted(out.sigTime.tolist()) == sorted([T0, T0 + 12 * H, T0 + H])


def test_dedupe_unfilled_blocks_90_minutes(A):
    rows = [trade(0, T0, sym='AAAUSDT', filled=False), trade(1, T0 + 60 * 60_000, sym='AAAUSDT'), trade(2, T0 + 100 * 60_000, sym='AAAUSDT')]
    out = A.dedupe(frame(rows))
    assert out.sigTime.tolist() == [T0, T0 + 100 * 60_000]


def test_dedupe_b2_has_longer_cooldown(A):
    rows = [trade(0, T0, sym='AAAUSDT', engine='B2_FLUSH_TOP60'), trade(1, T0 + 11 * H, sym='AAAUSDT', engine='B2_FLUSH_TOP60'),
            trade(2, T0 + 15 * H, sym='AAAUSDT', engine='B2_FLUSH_TOP60')]
    assert A.dedupe(frame(rows)).sigTime.tolist() == [T0, T0 + 15 * H]


# ------------------------------------------------------------------ фандинг
def test_cumf_and_funding_sign(A, tmp_path, monkeypatch):
    t = np.array([1_000, 2_000, 3_000], np.int64)
    monkeypatch.setattr(A, 'FUND', {'AAAUSDT': (t, np.concatenate([[0.0], np.cumsum([0.001, 0.002, -0.0005])]))})
    assert A.cumf('AAAUSDT', np.array([500, 1_000, 2_500, 9_000])).tolist() == pytest.approx([0.0, 0.001, 0.003, 0.0025])
    assert A.cumf('ZZZUSDT', np.array([1, 2])).tolist() == [0.0, 0.0]            # немає даних → нуль
    out = tmp_path / 'out'; out.mkdir()
    base = dict(engine='S1_SHORT', filled=True, pyr=False, pyrTime=0, slPct=0.02, R=0.5, rank=1.0, turn24=5e6, beTime=0)
    rows = [dict(base, sym='AAAUSDT', dir='LONG', sigTime=T0, fillTime=1_000, exitTime=3_000),
            dict(base, sym='AAAUSDT', dir='SHORT', sigTime=T0 + H, fillTime=1_000, exitTime=3_000)]
    pd.DataFrame(rows).to_csv(out / 'trades_x.csv', index=False)
    monkeypatch.setattr(A, 'OUT', str(out))
    d = A.load('x')
    delta = (0.001 + 0.002 - 0.0005) - 0.001                                     # сума ставок між заповненням (t=1000, включно) і виходом (t=3000)
    assert d.fundR.iloc[0] == pytest.approx(-delta / 0.02)                       # лонг платить додатну ставку
    assert d.fundR.iloc[1] == pytest.approx(+delta / 0.02)                       # шорт її отримує
    assert (d.Rnet - d.R).tolist() == pytest.approx(d.fundR.tolist())


# ------------------------------------------------------------------ портфель
def run_portfolio(A, rows, compounding=False, **kw):
    f, curve, eq = A.portfolio(frame(rows), compounding, **kw)
    return f, curve, eq


def test_portfolio_two_positions_per_engine(A):
    rows = [trade(i, T0, rank=10 - i, hold_h=30) for i in range(5)]          # 5 одночасних сигналів одного двигуна
    f, _, _ = run_portfolio(A, rows, **NO_GUARDS)
    assert len(f) == 2                                                       # не більше 2 ризикових позицій на двигун
    assert sorted(a['sym'] for a in f) == ['C0USDT', 'C1USDT']               # беруться сигнали з найвищим rank


def test_portfolio_four_slots_across_engines(A, monkeypatch):
    monkeypatch.setitem(A.ASYM, 'Q2_LONG_TOP10', 0.85)
    rows = [trade(i, T0, engine='S1_SHORT', hold_h=30) for i in range(3)] + [trade(10 + i, T0, engine='Q2_LONG_TOP10', hold_h=30, direction='LONG') for i in range(3)]
    f, _, _ = run_portfolio(A, rows, **NO_GUARDS)
    assert len(f) == 4 and {a['eng'] for a in f} == {'S1_SHORT', 'Q2_LONG_TOP10'}


def test_portfolio_turnover_filter(A):
    rows = [trade(0, T0, turn=1.9e6), trade(1, T0, turn=2.0e6)]
    f, _, _ = run_portfolio(A, rows, **NO_GUARDS)
    assert [a['sym'] for a in f] == ['C1USDT']


def test_portfolio_sleep_guard_kyiv_00_07(A):
    night = int(pd.Timestamp('2025-03-04 03:00', tz='UTC').timestamp() * 1000)    # 05:00 за Києвом
    day = int(pd.Timestamp('2025-03-04 10:00', tz='UTC').timestamp() * 1000)      # 12:00 за Києвом
    f, _, _ = run_portfolio(A, [trade(0, night), trade(1, day)], sleep_guard=True, dcap=False, guard_on=False)
    assert [a['sym'] for a in f] == ['C1USDT']
    f, _, _ = run_portfolio(A, [trade(0, night), trade(1, day)], sleep_guard=False, dcap=False, guard_on=False)
    assert len(f) == 2


def test_portfolio_symbol_cooldown_after_exit(A):
    rows = [trade(0, T0, sym='AAAUSDT'), trade(1, T0 + 5 * H, sym='AAAUSDT'), trade(2, T0 + 13 * H, sym='AAAUSDT')]
    f, _, _ = run_portfolio(A, rows, **NO_GUARDS)
    assert [a['T'] for a in f] == [T0, T0 + 13 * H]                         # другий сигнал — у cooldown 8 год після виходу


def test_portfolio_one_open_position_per_symbol(A):
    rows = [trade(0, T0, sym='AAAUSDT', hold_h=20), trade(1, T0 + 3 * H, sym='AAAUSDT')]
    f, _, _ = run_portfolio(A, rows, **NO_GUARDS)
    assert len(f) == 1


def test_portfolio_daily_target_six(A, monkeypatch):
    monkeypatch.setitem(A.ASYM, 'FLAG_CONT_4H', 0.85)
    rows = []
    for k in range(8):                                                        # 8 коротких угод підряд за добу від двох двигунів
        rows.append(trade(k, T0 + k * 2 * H, engine='S1_SHORT' if k % 2 else 'FLAG_CONT_4H', R=0.1, hold_h=0.5))
    f, _, _ = run_portfolio(A, rows, sleep_guard=False, dcap=False, guard_on=False, brake_on=False)
    assert len(f) == 6


def test_portfolio_daily_loss_cap(A):
    losers = [trade(i, T0 + i * 3 * H, R=-1.0, hold_h=1) for i in range(4)]    # −4R за добу
    soon = trade(10, T0 + 13 * H, R=0.5)                                       # через ~1 год після останнього збитку → блок
    later = trade(11, T0 + 40 * H, R=0.5)                                      # через >24 год → дозволено
    f, _, _ = run_portfolio(A, losers + [soon, later], sleep_guard=False, dcap=True, guard_on=False)
    assert [a['sym'] for a in f] == ['C0USDT', 'C1USDT', 'C2USDT', 'C3USDT', 'C11USDT']


def test_portfolio_three_sl_guard_halves_risk(A):
    rows = [trade(i, T0 + i * 10 * H, R=-1.0, hold_h=1) for i in range(5)]
    f_on, _, _ = run_portfolio(A, rows, sleep_guard=False, dcap=False, guard_on=True, brake_on=False)
    f_off, _, _ = run_portfolio(A, rows, sleep_guard=False, dcap=False, guard_on=False, brake_on=False)
    r_on = [a['risk'] for a in f_on]; r_off = [a['risk'] for a in f_off]
    assert r_on[:3] == pytest.approx(r_off[:3])
    assert r_on[3] == pytest.approx(r_off[3] / 2) and r_on[4] == pytest.approx(r_off[4] / 2)    # після трьох поспіль стопів — вдвічі менший ризик


def losing_streak(n, sl=0.02):
    return [trade(i, T0 + i * 10 * H, R=-1.0, hold_h=1, sl=sl) for i in range(n)] + [trade(99, T0 + n * 10 * H, R=0.5, sl=sl)]


def test_dd_brake_uses_configured_base_risk(A):
    """Регресія: R-складова DD-гальма = |просадка в R| × базовий ризик × 0.85. Раніше в порті було жорстко 2.5%,
    і при базі 1% гальмо спрацьовувало надто рано, занижуючи прибуток."""
    rows = losing_streak(8)
    f, _, _ = run_portfolio(A, rows, sleep_guard=False, dcap=False, guard_on=False, base_risk=1.0)
    risks = [a['risk'] for a in f]
    assert risks[0] == pytest.approx(11.5)                                  # 1% × 1.15 від 1000
    assert risks[-1] == pytest.approx(11.5)                                 # 8R×1%×0.85 = 6.8% < 15% і просадка капіталу 9% < 15% → гальма немає
    f, _, _ = run_portfolio(A, rows, sleep_guard=False, dcap=False, guard_on=False, base_risk=2.5)
    risks = [a['risk'] for a in f]
    assert risks[0] == pytest.approx(28.75)
    assert risks[-1] <= risks[0] * 0.75 + 1e-9                              # при 2.5% та сама серія вмикає гальмо


def test_dd_brake_levels(A):
    """База 2.5%: ризик 28.75; просадка капіталу ≥15% → ×0.75 (21.5625), ≥25% → ×0.5 (14.375)."""
    f, _, _ = run_portfolio(A, losing_streak(10), sleep_guard=False, dcap=False, guard_on=False, base_risk=2.5)
    risks = [a['risk'] for a in f]
    assert risks == pytest.approx([28.75] * 6 + [21.5625] * 4 + [14.375])


def test_compounding_changes_deposit(A):
    rows = [trade(0, T0, R=3.0), trade(1, T0 + 10 * H, R=0.0)]
    f_fix, _, eq_fix = run_portfolio(A, rows, False, **NO_GUARDS)
    f_cmp, _, eq_cmp = run_portfolio(A, rows, True, **NO_GUARDS)
    assert f_fix[0]['risk'] == f_cmp[0]['risk']
    assert f_cmp[1]['risk'] > f_fix[1]['risk']                              # після виграшу капітал, а отже й ризик, більший


def test_unfilled_signals_do_not_count_in_portfolio_result(A):
    f, curve, eq = run_portfolio(A, [trade(0, T0, filled=False), trade(1, T0 + 10 * H, R=1.0)], **NO_GUARDS)
    assert len(f) == 1 and eq > 1000.0


# ------------------------------------------------------------------ підсумки
def test_maxdd(A):
    curve = [(1, 1000.0), (2, 1100.0), (3, 990.0), (4, 1200.0), (5, 1080.0)]
    assert A.maxdd(curve, 1000.0) == pytest.approx(10.0)                    # 1100 → 990


def test_portfolio_summary_and_stats(A):
    f = [dict(R=1.0), dict(R=-0.5), dict(R=2.0), dict(R=-1.0)]
    s = A.portfolio_summary(f, [(1, 1000.0), (2, 1050.0)], 1050.0)
    assert s['n'] == 4 and s['wr'] == pytest.approx(50.0) and s['sumR'] == pytest.approx(1.5) and s['pf'] == pytest.approx(3.0 / 1.5)
    d = pd.DataFrame(dict(filled=[True, True, True, False], R=[1.0, -1.0, 2.0, 0.0], holdH=[1.0, 3.0, 5.0, 0.0]))
    st = A.stats(d)
    assert st['n'] == 3 and st['avgR'] == pytest.approx(2.0 / 3) and st['fill'] == pytest.approx(75.0) and st['medHold'] == 3.0
