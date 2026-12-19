"""Тести C-симулятора lab/hsim.c (порт Harness.kt з реплею застосунку v28.1) на невеликих синтетичних рядах.
1) вручну розраховані випадки: незаповнений ліміт, стоп на барі входу, гэп через стоп, тайм-ліміт, трейлінг із виходом у плюс;
2) диференційний тест: те саме на випадкових блуканнях, порівняно з незалежним Python-портом тієї самої логіки."""
import ctypes
import math

import numpy as np
import pytest

import paths

_p = np.ctypeslib.ndpointer
REASONS = dict(SL_SAMEBAR=0, SL=1, TRAIL=2, TRAIL_BE=3, TIME=4, UNFILLED=5, OPEN=6)


@pytest.fixture(scope='module')
def lib(tmp_path_factory):
    old = paths.WORK
    paths.WORK = str(tmp_path_factory.mktemp('work'))
    try:
        so = paths.build_lib('hsim')
    finally:
        paths.WORK = old
    lib = ctypes.CDLL(so)
    lib.hsim.argtypes = [ctypes.c_int, _p(np.int64), _p(np.int64), _p(np.int64), _p(np.int32), _p(np.float64), _p(np.float64), _p(np.float64), _p(np.float64),
                         _p(np.int32), _p(np.int32), _p(np.float64), _p(np.float64), _p(np.int64), _p(np.float64), _p(np.float64), _p(np.float64), _p(np.float64),
                         _p(np.int64), _p(np.float64), _p(np.int32), _p(np.int64)]
    lib.hsim.restype = None
    return lib


def ev(qs, d, mk, sl, fillpen=0.0005, stopslip=0.0, market=0, maxh=240, trmult=2.6, tr_start_R=-1e9, gstart=0, gend=None):
    return dict(qs=qs, d=d, mk=mk, sl=sl, fillpen=fillpen, stopslip=stopslip, market=market, maxh=maxh, trmult=trmult, tr_start_R=tr_start_R,
                gstart=gstart, gend=gend)


def run(lib, series, events):
    T, O, H, L, C = series
    n = len(events)
    gend = np.array([e['gend'] if e['gend'] is not None else len(T) - 1 for e in events], np.int64)
    col = lambda k, dt: np.ascontiguousarray([e[k] for e in events], dt)
    j = np.zeros(n, np.int64); px = np.zeros(n); reason = np.zeros(n, np.int32); be = np.zeros(n, np.int64)
    lib.hsim(n, col('qs', np.int64), col('gstart', np.int64), gend, col('d', np.int32), col('mk', np.float64), col('sl', np.float64),
             col('fillpen', np.float64), col('stopslip', np.float64), col('market', np.int32), col('maxh', np.int32), col('trmult', np.float64),
             col('tr_start_R', np.float64), T, O, H, L, C, j, px, reason, be)
    return j, px, reason, be


def flat_series(n=60, price=100.0):
    T = (np.arange(n) * 3600).astype(np.int64)
    a = np.full(n, price)
    return T, a.copy(), a.copy(), a.copy(), a.copy()


# ------------------------------------------------------------------ вручну розраховані випадки
def test_short_limit_not_filled(lib):
    T, O, H, L, C = flat_series()
    H[21] = 100.05                                          # ліміт шорта 100.08 з допуском 0.05% = 100.13: ціна не дійшла
    j, px, reason, be = run(lib, (T, O, H, L, C), [ev(qs=20, d=-1, mk=100.08, sl=102.0)])
    assert reason[0] == REASONS['UNFILLED'] and px[0] == 0.0 and j[0] == 21 and be[0] == -1


def test_short_stop_on_entry_bar(lib):
    T, O, H, L, C = flat_series()
    H[21] = 103.0                                           # і заповнення, і стоп 102 на тому ж барі
    j, px, reason, be = run(lib, (T, O, H, L, C), [ev(qs=20, d=-1, mk=100.08, sl=102.0, stopslip=0.001)])
    assert reason[0] == REASONS['SL_SAMEBAR'] and j[0] == 21
    assert px[0] == pytest.approx(102.0 * 1.001, rel=1e-14)


def test_short_stop_with_gap_uses_worse_open(lib):
    T, O, H, L, C = flat_series()
    H[21] = 100.2                                           # заповнення
    O[26], H[26], L[26], C[26] = 103.0, 104.0, 102.5, 103.5   # гэп угору через стоп 102
    j, px, reason, be = run(lib, (T, O, H, L, C), [ev(qs=20, d=-1, mk=100.08, sl=102.0, stopslip=0.0005, trmult=0.0)])
    assert reason[0] == REASONS['SL'] and j[0] == 26
    assert px[0] == pytest.approx(103.0 * 1.0005, rel=1e-14)    # гірша з двох: open бару, а не сам стоп


def test_long_stop_with_gap_uses_worse_open(lib):
    T, O, H, L, C = flat_series()
    L[21] = 99.8                                            # ліміт лонга 99.92 з допуском: заповнено
    O[30], H[30], L[30], C[30] = 97.0, 97.5, 96.0, 96.5     # гэп униз через стоп 98
    j, px, reason, be = run(lib, (T, O, H, L, C), [ev(qs=20, d=1, mk=99.92, sl=98.0, stopslip=0.0005, trmult=0.0)])
    assert reason[0] == REASONS['SL'] and j[0] == 30
    assert px[0] == pytest.approx(97.0 * (1 - 0.0005), rel=1e-14)


@pytest.mark.parametrize('market', [0, 1])
def test_time_exit_after_maxh(lib, market):
    T, O, H, L, C = flat_series()
    H[21] = 100.2                                           # щоб лімітний шорт заповнився
    C[26] = 100.0
    j, px, reason, be = run(lib, (T, O, H, L, C), [ev(qs=20, d=-1, mk=100.08, sl=105.0, market=market, maxh=5, trmult=0.0)])
    assert reason[0] == REASONS['TIME'] and j[0] == 21 + 5     # вихід на закритті бару через maxh годин від входу
    assert px[0] == C[26]


def test_trail_exit_without_breakeven(lib):
    T, O, H, L, C = flat_series()
    for k, c in ((21, 100.0), (22, 100.5), (23, 101.0)):    # невеликий підйом: трейлінг підтягне стоп, але нижче входу
        O[k], C[k] = C[k - 1], c
        H[k], L[k] = c + 0.1, c - 0.1
    O[24], H[24], L[24], C[24] = 101.0, 101.1, 99.0, 99.2   # просадка нижче підтягнутого стопу
    j, px, reason, be = run(lib, (T, O, H, L, C), [ev(qs=20, d=1, mk=100.0, sl=98.0, market=1)])
    assert reason[0] == REASONS['TRAIL'] and be[0] == -1
    assert 98.0 < px[0] < 100.0                              # стоп підтягнуто (вище початкового), але ще не в беззбиток


def test_trail_exit_after_breakeven(lib):
    n = 120
    T = (np.arange(n) * 3600).astype(np.int64)
    C = np.full(n, 100.0)
    for k in range(31, 71):
        C[k] = 100.0 * 1.005 ** (k - 30)
    C[71:] = C[70]
    O = np.r_[C[0], C[:-1]]
    H = np.maximum(O, C) * 1.001
    L = np.minimum(O, C) * 0.999
    O[80], L[80], C[80], H[80] = C[79], C[79] * 0.9, C[79] * 0.92, C[79]      # різкий обвал
    j, px, reason, be = run(lib, (T, O, H, L, C), [ev(qs=29, d=1, mk=100.0, sl=98.0, market=1, stopslip=0.0005)])
    assert reason[0] == REASONS['TRAIL_BE'] and be[0] > 0
    assert j[0] == 80 and px[0] > 100.0                      # вихід у плюс по підтягнутому стопу


def test_open_position_at_end_of_data(lib):
    T, O, H, L, C = flat_series(40)
    j, px, reason, be = run(lib, (T, O, H, L, C), [ev(qs=20, d=-1, mk=100.0, sl=110.0, market=1, trmult=0.0, gend=39)])
    assert reason[0] == REASONS['OPEN'] and j[0] == 39 and px[0] == 0.0


def test_signal_on_last_bar_is_open_not_unfilled(lib):
    T, O, H, L, C = flat_series(30)
    j, px, reason, be = run(lib, (T, O, H, L, C), [ev(qs=29, d=-1, mk=100.0, sl=102.0, gend=29)])
    assert reason[0] == REASONS['OPEN']


# ------------------------------------------------------------------ диференційний тест проти Python-порту
def py_hsim(e, T, O, H, L, C):
    """Незалежний порт тієї самої логіки (див. коментарі у lab/hsim.c): повертає (j, px, reason, be)."""
    q = e['qs'] + 1; dd = e['d']; m = e['mk']; sl = e['sl']; ss = e['stopslip']
    if q > e['gend']:
        return q, 0.0, 6, -1
    if e['market']:
        filled = True
    elif dd > 0:
        filled = L[q] <= m * (1.0 - e['fillpen'])
    else:
        filled = H[q] >= m * (1.0 + e['fillpen'])
    if not filled:
        return q, 0.0, 5, -1
    fill_t = int(T[q]) + (60 if e['market'] else 1800)
    effsl = sl; be = -1
    if (L[q] <= sl) if dd > 0 else (H[q] >= sl):
        return q, (sl * (1.0 - ss) if dd > 0 else sl * (1.0 + ss)), 0, -1
    for j in range(q + 1, e['gend'] + 1):
        if (L[j] <= effsl) if dd > 0 else (H[j] >= effsl):
            px = min(effsl, O[j]) if dd > 0 else max(effsl, O[j])
            px = px * (1.0 - ss) if dd > 0 else px * (1.0 + ss)
            return j, px, (1 if effsl == sl else (3 if be >= 0 else 2)), be
        end_t = int(T[j]) + 3600
        if end_t - fill_t >= e['maxh'] * 3600:
            return j, C[j], 4, be
        if e['trmult'] > 0.0:
            s = 0.0
            for k in range(j - 13, j + 1):
                pc = C[k - 1] if k - 1 >= e['gstart'] else C[k]
                a1, a2, a3 = H[k] - L[k], abs(H[k] - pc), abs(L[k] - pc)
                s += max(a1, a2, a3)
            atr = max(s / 14.0, C[j] * 0.004)
            risk = max(abs(m - sl), m * 0.005)
            closed_r = (C[j] - m) / risk if dd > 0 else (m - C[j]) / risk
            if closed_r >= e['tr_start_R']:
                cand = C[j] - atr * e['trmult'] if dd > 0 else C[j] + atr * e['trmult']
                valid = (C[j] - cand >= atr * 0.35) if dd > 0 else (cand - C[j] >= atr * 0.35)
                improves = (cand > effsl * 1.0005) if dd > 0 else (cand < effsl * 0.9995)
                if valid and improves:
                    effsl = cand
                    if be < 0 and ((effsl >= m) if dd > 0 else (effsl <= m)):
                        be = end_t
    return e['gend'], 0.0, 6, be


def random_walk(rng, n=500, sigma=0.008):
    ret = rng.normal(0, sigma, n)
    C = 100.0 * np.exp(np.cumsum(ret))
    O = np.r_[C[0], C[:-1]]
    H = np.maximum(O, C) * (1 + np.abs(rng.normal(0, sigma / 2, n)))
    L = np.minimum(O, C) * (1 - np.abs(rng.normal(0, sigma / 2, n)))
    return (np.arange(n) * 3600).astype(np.int64), O, H, L, C


@pytest.mark.parametrize('seed', [1, 2, 3])
def test_c_matches_python_port_on_random_walks(lib, seed):
    rng = np.random.default_rng(seed)
    series = random_walk(rng)
    T, O, H, L, C = series
    events = []
    for _ in range(300):
        q = int(rng.integers(20, 420)); d = int(rng.choice([-1, 1])); market = int(rng.integers(0, 2))
        dist = float(rng.uniform(0.013, 0.036))
        maker = O[q + 1] * (1.0 - d * 0.0008)
        es = float(rng.choice([0.0, 0.0003, 0.002]))
        mk = O[q + 1] * (1.0 + d * es) if market else maker
        events.append(ev(qs=q, d=d, mk=mk, sl=maker * (1.0 - d * dist), fillpen=float(rng.choice([0.0005, 0.0015])), stopslip=float(rng.choice([0.0, 0.0005, 0.004])),
                         market=market, maxh=int(rng.choice([6, 24, 72, 240])), trmult=float(rng.choice([0.0, 2.6, 2.6, 3.2])),
                         tr_start_R=float(rng.choice([-1e9, -1e9, 0.5, 1.0])), gstart=0, gend=len(T) - 1))
    j, px, reason, be = run(lib, series, events)
    seen = set()
    for i, e in enumerate(events):
        pj, ppx, preason, pbe = py_hsim(e, T, O, H, L, C)
        assert (j[i], reason[i], be[i]) == (pj, preason, pbe), (i, e)
        assert math.isclose(px[i], ppx, rel_tol=1e-12, abs_tol=1e-12), (i, e)
        seen.add(int(reason[i]))
    assert {0, 1, 2, 4, 5} <= seen                           # тест справді охоплює різні причини виходу
