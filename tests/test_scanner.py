"""scanner/q2_scanner.py: індикатори, генератор сигналів Q2*, повний цикл сканування й супровід позиції — без мережі
(відповіді біржі підміняються синтетичними). Збіг із лабораторними сигналами на реальній історії перевіряє крок 15 (lab/parity_scanner.py)."""
import csv
import datetime
import os
import re
import subprocess
import sys
import types

import numpy as np
import pandas as pd
import pytest

import q2_scanner as S

UTC = datetime.timezone.utc


# ------------------------------------------------------------------ індикатори
def test_ema_global_matches_pandas():
    c = np.random.default_rng(0).normal(100, 2, 300)
    k = 2 / 51
    assert np.allclose(S.ema_global(c, k), pd.Series(c).ewm(alpha=k, adjust=False).mean().to_numpy())


def test_ema_win_is_ema_seeded_at_window_start():
    c = np.random.default_rng(1).normal(100, 3, 120)
    k = 2 / (20 + 1); L = 30
    got = S.ema_win(c, 20, L)
    for i in (0, 5, 29, 30, 60, 119):
        s = max(0, i - (L - 1)); e = c[s]
        for j in range(s + 1, i + 1):
            e = k * c[j] + (1 - k) * e
        assert got[i] == pytest.approx(e, rel=1e-12)


def test_wilder_and_atr():
    rng = np.random.default_rng(2)
    c = 100 + np.cumsum(rng.normal(0, 1, 200)); h = c + rng.random(200); l = c - rng.random(200)
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    ref = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    assert np.allclose(S.atr_wilder(h, l, c, 14), ref)


def test_roll_and_shift1():
    x = np.arange(10, dtype=float)
    r = S.roll(x, 3, np.mean)
    assert np.isnan(r[:2]).all() and r[2:].tolist() == pytest.approx(pd.Series(x).rolling(3).mean().to_numpy()[2:].tolist())
    assert np.isnan(S.roll(np.arange(2.0), 3, np.mean)).all()
    y = S.shift1(x)
    assert np.isnan(y[0]) and y[1:].tolist() == x[:-1].tolist()


def test_agg4_keeps_only_complete_contiguous_4h_groups():
    base = 14400 * 1000
    hours = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 19]      # група 8–11 неповна, група 16–19 з дірою
    t = base + 3600 * np.array(hours)
    n = len(t); o = np.arange(n) + 100.0; c = np.arange(n) + 200.0; h = c + 5; l = o - 5; amt = np.ones(n)
    r = S.agg4(t, o, h, l, c, amt)
    assert r['t'].tolist() == [base, base + 4 * 3600, base + 12 * 3600]
    assert r['o'][0] == o[0] and r['c'][0] == c[3] and r['h'][0] == h[:4].max() and r['l'][0] == l[:4].min()
    assert r['tv'].tolist() == [4.0, 4.0, 4.0] and r['end'].tolist() == [3, 7, 13]


def test_turn24_series_counts_missing_hours_as_zero():
    t = 3600 * np.arange(30); amt = np.ones(30)
    assert S.turn24_series(t, amt).tolist() == [float(min(i + 1, 24)) for i in range(30)]
    t2 = 3600 * np.array([0, 1, 2, 4, 5])
    assert S.turn24_series(t2, np.array([1.0, 2, 3, 4, 5])).tolist() == [1, 3, 6, 10, 15]
    t3 = 3600 * np.array([0, 30])
    assert S.turn24_series(t3, np.array([7.0, 1.0])).tolist() == [7.0, 1.0]   # через 30 год стара година вже поза 24-годинним вікном


def test_daily_turnover():
    t = np.array([0, 3600, 86400, 86400 + 3600, 5 * 86400])
    assert S.daily_turnover(t, np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 0, 3).tolist() == [3.0, 7.0, 0.0]   # доба 5 поза вікном


def test_r30_matrix_is_known_only_from_next_day_and_needs_20_days():
    flat = np.full((1, 60), 10.0)
    out = S.r30_matrix(flat)
    assert (out[0, :20] == 0).all() and np.allclose(out[0, 20:], 10.0)
    ramp = np.arange(60, dtype=float)[None, :]
    out = S.r30_matrix(ramp)
    assert out[0, 40] == pytest.approx(np.arange(10, 40).mean())              # доби 10..39: на початок доби 40 відомі всі 30
    assert out[0, 25] == pytest.approx(np.arange(0, 25).mean())              # менше 30 діб: середнє за наявні (≥ 20)


def test_btc_regime_bull_and_bear():
    bull, bear = S.btc_regime(100 * 1.001 ** np.arange(400))
    assert bull[-1] and not bear[-1]
    bull, bear = S.btc_regime(100 * 0.999 ** np.arange(400))
    assert bear[-1] and not bull[-1]


def test_universe_has_no_stablecoins():
    assert 'BTC' in S.UNIVERSE and not [s for s in S.STABLE if s.replace('_USDT', '') in S.UNIVERSE]


# ------------------------------------------------------------------ сигнал Q2* на синтетичній монеті
def make_coin(n4=300, jump=0.15, last_amt_mult=5.0, seed=0):
    """1H-свічки: коливання навколо 100 без тренду (n4 4H-свічок), в останній 4H-свічці — пробій угору на jump з сплеском обігу."""
    rng = np.random.default_rng(seed)
    n = n4 * 4
    t = 14400 * 1_000_000 + 3600 * np.arange(n)
    c = 100 + 2 * np.sin(np.arange(n) / 50.0) + rng.normal(0, 0.2, n)
    amt = 1e6 * (1 + 0.2 * rng.random(n))
    c[-4:] = 100 * (1 + jump * np.array([0.25, 0.5, 0.75, 1.0]))
    amt[-4:] *= last_amt_mult
    o = np.r_[c[0], c[:-1]]
    return t, o, np.maximum(o, c) + 0.2, np.minimum(o, c) - 0.2, c, amt


def test_signal_on_breakout_with_volume_spike():
    r = S.signals_coin(*make_coin())
    assert r['sig'][-1]
    assert not r['sig'][:210].any()                                           # прогрів: перші 210 4H-свічок сигналів не дають
    expect = np.clip(1.45 * r['atr4'][-1] / r['c'][-1], 0.013, 0.036)
    assert r['dist'][-1] == pytest.approx(expect) and 0.013 <= r['dist'][-1] <= 0.036
    assert r['vz'][-1] >= S.VZMIN


def test_no_signal_without_breakout_or_without_volume():
    assert not S.signals_coin(*make_coin(jump=0.0))['sig'][-1]               # ціна не пробила максимум 42 свічок
    assert not S.signals_coin(*make_coin(last_amt_mult=1.0))['sig'][-1]      # пробій без сплеску обігу


def test_no_signal_when_close_is_below_ema50():
    t, o, h, l, c, amt = make_coin(jump=0.0)
    c = c.copy(); c[:-4] += np.linspace(60, 0, len(c) - 4)                   # довге падіння: EMA50 далеко вище поточної ціни
    c[-4:] = c[-5] * np.array([1.001, 1.002, 1.003, 1.004])
    o = np.r_[c[0], c[:-1]]
    amt = amt.copy(); amt[-4:] *= 5
    r = S.signals_coin(t, o, np.maximum(o, c) + 0.2, np.minimum(o, c) - 0.2, c, amt)
    assert not r['sig'][-1]


# ------------------------------------------------------------------ повний цикл scan_live на «підробленій» біржі
SYMS = ['ETH', 'SOL', 'XRP', 'DOGE', 'ADA', 'AVAX', 'LINK', 'LTC', 'BCH', 'DOT', 'ATOM', 'NEAR']
HOT = 'SOL_USDT'
NOW_BASE = 14400 * 123_456                                                  # межа 4H-свічки


def fake_series(sym, t, now, hot=True, btc_trend=+1, hot_vol=5.0):
    h = (t // 3600).astype(float)
    last4 = (now // 14400) * 14400 - 14400                                  # початок останньої закритої 4H-свічки
    if sym == 'BTC_USDT':
        c = 30000.0 * (1 + btc_trend * 0.0004) ** (h - h[0]); amt = np.full(len(t), 5e7)
    else:
        i = SYMS.index(sym.replace('_USDT', ''))
        c = 100.0 * (1 + 0.01 * np.sin(h / 17.0 + i))
        amt = np.full(len(t), 1e6 * (3.0 if sym == HOT else 1.0 - 0.03 * i))
        if hot and sym == HOT:
            m = t >= last4; k = ((t - last4) // 3600 + 1).astype(float)
            c = np.where(m, c * (1 + 0.04 * k), c); amt = np.where(m, amt * hot_vol, amt)
    o = np.r_[c[0], c[:-1]]
    return o, np.maximum(o, c) * 1.001, np.minimum(o, c) * 0.999, c, amt


def install_fake_exchange(monkeypatch, now, **kw):
    def fake_get(path, tries=5):
        if path == '/ticker':
            return {'data': [{'symbol': s + '_USDT', 'amount24': 1e9 - 1e6 * i} for i, s in enumerate(SYMS)] + [{'symbol': 'XAUT_USDT', 'amount24': 5e9}]}
        if path == '/detail':
            return {'data': [{'symbol': 'XAUT_USDT', 'conceptPlate': ['mc-trade-zone-tradfi']}]}
        m = re.match(r'/kline/([A-Z0-9_]+)\?interval=Min60&start=(\d+)&end=(\d+)', path)
        assert m, path
        sym, a, b = m.group(1), int(m.group(2)), int(m.group(3))
        t = np.arange(a, b, 3600)
        o, h, l, c, amt = fake_series(sym, t, now, **kw)
        return {'data': {'time': t.tolist(), 'open': o.tolist(), 'high': h.tolist(), 'low': l.tolist(), 'close': c.tolist(), 'amount': amt.tolist()}}
    monkeypatch.setattr(S, '_get', fake_get)
    monkeypatch.setattr(S, 'time', types.SimpleNamespace(time=lambda: now, sleep=lambda s: None))


def test_scan_live_finds_breakout_and_logs_it(monkeypatch, tmp_path, capsys):
    now = NOW_BASE + 120                                                    # через 2 хв після закриття 4H-свічки
    install_fake_exchange(monkeypatch, now)
    log = tmp_path / 'sig.csv'
    S.scan_live(risk_usd=10.0, log=str(log))
    out = capsys.readouterr().out
    assert 'бичачий' in out and 'SOL' in out.split('Топ-10')[1].splitlines()[0]
    assert 'СИГНАЛ LONG SOL_USDT' in out and 'для ризику 10.00 USDT' in out
    assert 'XAUT' not in out and out.count('СИГНАЛ LONG') == 1               # TradFi-контракт відсіяно, сигнал лише по SOL
    rows = list(csv.DictReader(open(log, encoding='utf-8')))
    assert len(rows) == 1 and rows[0]['symbol'] == HOT and rows[0]['btc_bear'] == '0'
    assert float(rows[0]['age_h']) == pytest.approx(120 / 3600, abs=0.01)
    ref = float(rows[0]['ref_price']); dist = float(rows[0]['dist']); stop = float(rows[0]['stop'])
    assert stop == pytest.approx(ref * 0.9992 * (1 - dist), rel=1e-4) and 0.013 <= dist <= 0.036     # dist у журналі округлено до 5 знаків
    S.scan_live(log=str(log))                                               # другий запуск дописує в той самий журнал
    assert len(list(csv.DictReader(open(log, encoding='utf-8')))) == 2


def test_scan_live_without_breakout(monkeypatch, tmp_path, capsys):
    install_fake_exchange(monkeypatch, NOW_BASE + 120, hot=False)
    S.scan_live(log=str(tmp_path / 'sig.csv'))
    assert 'Сигналів Q2* на останній закритій 4H-свічці немає' in capsys.readouterr().out
    assert not (tmp_path / 'sig.csv').exists()


def test_scan_live_is_silent_in_bear_regime(monkeypatch, tmp_path, capsys):
    install_fake_exchange(monkeypatch, NOW_BASE + 120, btc_trend=-1)
    S.scan_live(log=str(tmp_path / 'sig.csv'))
    out = capsys.readouterr().out
    assert 'ВЕДМЕЖИЙ' in out and 'СИГНАЛ' not in out and not (tmp_path / 'sig.csv').exists()


def test_scan_live_exits_without_btc_candles(monkeypatch):
    monkeypatch.setattr(S, '_get', lambda path, tries=5: None)
    monkeypatch.setattr(S, 'time', types.SimpleNamespace(time=lambda: NOW_BASE, sleep=lambda s: None))
    with pytest.raises(SystemExit):
        S.scan_live()


# ------------------------------------------------------------------ супровід позиції (--manage)
def install_fake_klines(monkeypatch, t0, closes_after, now):
    """1H-свічки: 20 год рівно 100 до входу (свічка t0), далі closes_after по одній на годину."""
    n_pre = 20
    c = np.r_[np.full(n_pre, 100.0), np.asarray(closes_after, float)]
    t = t0 - 3600 * n_pre + 3600 * np.arange(len(c))
    o = np.r_[c[0], c[:-1]]
    arr = (t, o, np.maximum(o, c) * 1.001, np.minimum(o, c) * 0.999, c, np.full(len(c), 1e6))
    monkeypatch.setattr(S, 'klines', lambda sym, a, b: arr)
    monkeypatch.setattr(S, 'time', types.SimpleNamespace(time=lambda: now, sleep=lambda s: None))


def iso(t):
    return datetime.datetime.fromtimestamp(t, UTC).strftime('%Y-%m-%dT%H:%M:%S')


def test_manage_trails_stop_up(monkeypatch, capsys):
    t0 = NOW_BASE
    closes = 100.0 * 1.003 ** np.arange(1, 41)                              # 40 год повільного росту
    install_fake_klines(monkeypatch, t0, closes, now=t0 + 41 * 3600 + 60)
    S.manage('SOL_USDT', iso(t0), 100.0, 97.5)
    out = capsys.readouterr().out
    m = re.search(r'поточний стоп-трейлінг ([0-9.e+-]+)', out)
    assert m and 97.5 < float(m.group(1)) < closes[-1]
    assert 'Вихід за часом' in out and iso(t0 + 241 * 3600)[:13].replace('T', ' ') in out


def test_manage_reports_stop_hit(monkeypatch, capsys):
    t0 = NOW_BASE
    closes = np.r_[100.0 * 1.003 ** np.arange(1, 21), np.full(10, 80.0)]    # ріст, потім обвал нижче будь-якого стопу
    install_fake_klines(monkeypatch, t0, closes, now=t0 + 31 * 3600 + 60)
    S.manage('SOL_USDT', iso(t0), 100.0, 97.5)
    assert 'вже був би зачеплений' in capsys.readouterr().out


def test_manage_requires_entry_candle(monkeypatch):
    t0 = NOW_BASE
    install_fake_klines(monkeypatch, t0, [100.0] * 30, now=t0 + 31 * 3600)
    with pytest.raises(SystemExit):
        S.manage('SOL_USDT', iso(t0 + 1800), 100.0, 97.5)                    # час, якого немає серед годинних свічок


def test_cli_help_runs_offline():
    script = os.path.join(os.path.dirname(os.path.abspath(S.__file__)), 'q2_scanner.py')
    r = subprocess.run([sys.executable, script, '--help'], capture_output=True, text=True, encoding='utf-8')
    assert r.returncode == 0 and '--risk-usd' in r.stdout and '--manage' in r.stdout
