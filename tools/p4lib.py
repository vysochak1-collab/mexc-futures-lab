"""
Точна реконструкція правил P4 (S1_4H_SQUEEZE + T1_96H_NO_BEAR) з mexc-ai-trader v28.0
на реальних 1H-свічках MEXC. Індикатори векторизовані, але відтворюють саме "вікна" додатка:
 - 1H: 210 свічок -> 209 закритих (EMA200 засіяна першою свічкою вікна)
 - 4H: 60 свічок  -> 59 закритих (EMA50/ATR засіяні першою свічкою вікна)
"""
import json, math
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
from scipy.signal import lfilter

H = 3600
W1 = 209      # закритих 1H-свічок у вікні додатка
W4 = 59       # закритих 4H-свічок у вікні додатка


# ----------------------------------------------------------------- дані
def load_all(paths, t_last=None):
    D = {}
    for p in paths:
        d = json.load(open(p))
        for s, v in d.items():
            t = np.array(v['t'], dtype=np.int64)
            c = np.array(v['c'], dtype=np.float64)
            if t_last is not None:
                m = t <= t_last
                t, c = t[m], c[m]
            D[s] = dict(t=t, o=c[:, 0], h=c[:, 1], l=c[:, 2], c=c[:, 3], v=c[:, 4])
    return D


# ----------------------------------------------------------------- базові функції
def ema_global(c, k):
    return lfilter([k], [1.0, -(1.0 - k)], c, zi=[(1.0 - k) * c[0]])[0]


def ema_win(c, period, L):
    """EMA, засіяна першим закриттям вікна довжини L (як calcEma у додатку)."""
    k = 2.0 / (period + 1.0)
    E = ema_global(c, k)
    idx = np.arange(len(c))
    s = np.maximum(0, idx - (L - 1))
    w = (1.0 - k) ** (idx - s)
    return E - w * (E[s] - c[s])


def roll_sum(x, w):
    cs = np.cumsum(np.insert(x, 0, 0.0))
    out = np.full(len(x), np.nan)
    out[w - 1:] = cs[w:] - cs[:-w]
    return out


def tr_array(h, l, c):
    cp = np.empty_like(c)
    cp[0] = c[0]
    cp[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - cp), np.abs(l - cp)))
    tr[0] = h[0] - l[0]
    return tr


def atr_sma(h, l, c, n=14):
    tr = tr_array(h, l, c)
    a = roll_sum(tr, n) / n
    a[:n] = np.nan          # перші n барів: tr[0] не береться
    return a


def roll_max_prev(x, w):
    """max по попередніх w барах (i-w..i-1)."""
    out = np.full(len(x), np.nan)
    if len(x) > w:
        M = swv(x, w).max(axis=1)
        out[w:] = M[:len(x) - w]
    return out


def roll_min_prev(x, w):
    out = np.full(len(x), np.nan)
    if len(x) > w:
        M = swv(x, w).min(axis=1)
        out[w:] = M[:len(x) - w]
    return out


# ----------------------------------------------------------------- контекст BTC (detectV280BtcContext)
REG_STORM, REG_SQZ, REG_BULL, REG_BEAR, REG_CHOP = 0, 1, 2, 3, 4


def btc_context(o, h, l, c):
    n = len(c)
    ema50 = ema_win(c, 50, W1)
    ema200 = ema_win(c, 200, W1)
    atr = np.maximum(atr_sma(h, l, c, 14), c * 0.003)
    bull = (c > ema200) & (c > ema50)
    bear = (c < ema200) & (c < ema50)
    lc = np.log(np.maximum(c, 1e-6))

    def lag(k):
        r = np.full(n, np.nan)
        r[k:] = lc[k:] - lc[:-k]
        return r
    r3, r6, r24 = lag(3), lag(6), lag(24)
    hi24 = roll_max_prev(h, 24)
    lo24 = roll_min_prev(l, 24)
    rng24 = (hi24 - lo24) / c
    dist = np.abs(c - ema50) / atr
    ad = np.abs(np.diff(c, prepend=c[0]))
    path = roll_sum(ad, 72)
    er72 = np.full(n, 0.5)
    net = np.abs(c[72:] - c[:-72])
    er72[72:] = net / np.maximum(path[72:], 1e-9)
    r1 = np.diff(lc, prepend=lc[0])
    S1 = roll_sum(r1, 24)
    S2 = roll_sum(r1 * r1, 24)
    mean = S1 / 24.0
    rv = np.sqrt(np.maximum(S2 / 24.0 - mean * mean, 0.0))
    rv[:24] = np.nan
    volPct = np.full(n, np.nan)
    if n > 185:
        Wn = swv(rv, 185)                      # вікна по 185 значень rv
        vp = (Wn[:, :-1] < Wn[:, -1:]).mean(axis=1)
        volPct[184:] = vp
    isChop = ((dist < 0.85) & (rng24 < 0.022)) | (er72 < 0.12)
    storm = (np.abs(r3) >= 0.024) | (np.abs(r6) >= 0.036) | (volPct >= 0.88)
    sq = (~storm) & (volPct <= 0.25) & (rng24 < 0.020)
    reg = np.where(storm, REG_STORM,
          np.where(sq, REG_SQZ,
          np.where(bull & ~isChop, REG_BULL,
          np.where(bear & ~isChop, REG_BEAR, REG_CHOP))))
    valid = np.arange(n) >= 208
    return dict(bull=bull, bear=bear, r3=r3, r6=r6, r24=r24, isChop=isChop, reg=reg,
                volPct=volPct, rng24=rng24, dist=dist, er72=er72, valid=valid,
                ema50=ema50, ema200=ema200)


# ----------------------------------------------------------------- ознаки альта 1H (T1 + загальні)
def alt_1h(S, btc, t0b, cs):
    """S: dict t,o,h,l,c,v одного альта. Повертає масиви ознак на кожному 1H-барі."""
    t, o, h, l, c, v = S['t'], S['o'], S['h'], S['l'], S['c'], S['v']
    n = len(c)
    atr14 = atr_sma(h, l, c, 14)
    atr = np.maximum(atr14, c * 0.004)
    atrPct = atr / np.maximum(c, 1e-6)
    ema50 = ema_win(c, 50, W1)
    ema200 = ema_win(c, 200, W1)
    # молоді монети: період EMA200 = min(200, n-1), де n = кількість закритих барів (< 209)
    for i in range(99, min(n, 208)):
        L = i + 1
        per = min(200, L - 1)
        k = 2.0 / (per + 1.0)
        e = c[0]
        for j in range(1, L):
            e = c[j] * k + e * (1.0 - k)
        ema200[i] = e
    # volZ20: попередні 20 барів (стійке обчислення std через ковзні вікна, без різниці кумулятивних сум)
    mean = np.full(n, np.nan)
    sdv = np.full(n, np.nan)
    if n > 20:
        Wv = swv(v, 20)
        mean[20:] = Wv.mean(axis=1)[:n - 20]
        sdv[20:] = Wv.std(axis=1)[:n - 20]
    vmean = np.maximum(mean, 1e-6)
    vstd = np.maximum(np.sqrt(sdv ** 2 + (mean - vmean) ** 2), vmean * 0.1)
    volZ = np.clip((v - vmean) / vstd, -3.0, 4.0)
    rng = np.maximum(h - l, 1e-9)
    body = np.abs(c - o) / rng
    donHi = roll_max_prev(h, 96)
    donLo = roll_min_prev(l, 96)
    lc = np.log(np.maximum(c, 1e-6))
    r24 = np.full(n, np.nan)
    r24[24:] = lc[24:] - lc[:-24]
    # прив'язка до BTC-індексу
    ib = ((t - t0b) // H).astype(np.int64)
    okb = (ib >= 0) & (ib < len(btc['bull']))
    ibc = np.clip(ib, 0, len(btc['bull']) - 1)
    b_bull = np.where(okb, btc['bull'][ibc], False)
    b_bear = np.where(okb, btc['bear'][ibc], False)
    b_r3 = np.where(okb, btc['r3'][ibc], np.nan)
    b_r24 = np.where(okb, btc['r24'][ibc], np.nan)
    b_chop = np.where(okb, btc['isChop'][ibc], True)
    b_reg = np.where(okb, btc['reg'][ibc], REG_CHOP)
    b_valid = np.where(okb, btc['valid'][ibc], False)
    # 24h оборот у USDT (як ticker.amount24): сума vol*contractSize*close за 24 закритих бари
    turn = np.full(n, np.nan)
    tv = v * cs * c
    s24 = roll_sum(tv, 24)
    turn[23:] = s24[23:]
    # T1
    scan_hour = ((t + H) // H) % 24                 # UTC-година моменту сканування (закриття бару)
    not_nypm = ~((scan_hour >= 17) & (scan_hour <= 23))
    idx = np.arange(n)
    gate = (idx >= 99) & b_valid & not_nypm & (~b_chop) & (b_reg != REG_SQZ) & (b_reg != REG_BEAR) \
        & (atrPct <= 0.032) & (atrPct >= 0.0035) & (volZ >= 1.2) & (body >= 0.45)
    up = gate & (c > donHi) & (c > ema50) & (ema50 > ema200) & (~b_bear) & (b_r3 > -0.012)
    dn = gate & (~up) & (c < donLo) & (c < ema50) & (ema50 < ema200) & (~b_bull) & (b_r3 < 0.012)
    rs24 = r24 - b_r24
    t1_rank = volZ + np.where(up, rs24, -rs24) * 10.0
    slT1 = np.clip(atr * 2.0, c * 0.0115, c * 0.0320)
    return dict(atr14=atr14, atr=atr, atrPct=atrPct, ema50=ema50, ema200=ema200, volZ=volZ, body=body,
                donHi=donHi, donLo=donLo, up=up, dn=dn, t1_rank=t1_rank, slT1=slT1, turn=turn,
                b_bull=b_bull, b_bear=b_bear, b_valid=b_valid, ib=ib, rs24=rs24)


# ----------------------------------------------------------------- 4H агрегація та S1
def agg4h(S):
    t, o, h, l, c, v = S['t'], S['o'], S['h'], S['l'], S['c'], S['v']
    g = t // 14400
    chg = np.flatnonzero(np.diff(g)) + 1
    starts = np.r_[0, chg]
    ends = np.r_[chg, len(t)]
    cnt = ends - starts
    ok = (cnt == 4) & (t[starts] % 14400 == 0)
    ok &= (t[np.minimum(ends - 1, len(t) - 1)] - t[starts] == 3 * H)
    st, en = starts[ok], ends[ok]
    if len(st) == 0:
        return None
    return dict(t4=(g[st] * 14400), o4=o[st], c4=c[en - 1],
                h4=np.maximum.reduceat(h, starts)[ok], l4=np.minimum.reduceat(l, starts)[ok],
                v4=np.add.reduceat(v, starts)[ok], i_last=en - 1)


def s1_features(A):
    """Для кожного 4H-бара j (останній закритий у вікні 59 барів) — чи виконано ядро S1 (без BTC/ATR-1H фільтрів)."""
    o4, h4, l4, c4, v4 = A['o4'], A['h4'], A['l4'], A['c4'], A['v4']
    m = len(c4)
    j = np.arange(m)
    s = np.maximum(0, j - (W4 - 1))
    k = 2.0 / 51.0
    E = ema_global(c4, k)
    e50 = E - (1.0 - k) ** (j - s) * (E[s] - c4[s])
    tr = tr_array(h4, l4, c4)
    r = 13.0 / 14.0
    x = tr.copy()
    x[0] = 0.0
    S = lfilter([1.0], [1.0, -r], x)
    seed = np.maximum(h4 - l4, c4 * 0.008)

    def a14(p, sa):
        idx = p - sa
        rp = r ** idx
        return rp * seed[sa] + (S[p] - rp * S[sa]) / 14.0

    a14_last = a14(j, s)
    C1 = np.concatenate([[0.0], np.cumsum(c4)])
    C2 = np.concatenate([[0.0], np.cumsum(c4 * c4)])
    run = np.zeros(m, dtype=np.int64)
    alive = np.ones(m, dtype=bool)
    for q in range(0, 44):
        p = j - 1 - q
        pv = p >= 0
        pp = np.where(pv, p, 0)
        idx = pp - s
        ok = pv & (idx >= 15)
        ws = np.maximum(s, pp - 19)
        cnt = (pp - ws + 1).astype(np.float64)
        sm = C1[pp + 1] - C1[ws]
        sq = C2[pp + 1] - C2[ws]
        mean = sm / cnt
        sd = np.sqrt(np.maximum(sq / cnt - mean * mean, 0.0))
        a = a14(pp, s)
        inS = ok & ((2.0 * sd) < (1.55 * a))
        alive &= inS
        run += alive
    # volZ 4H: попередні 20 барів (стійке обчислення)
    meanV = np.full(m, np.nan)
    sdV = np.full(m, np.nan)
    if m > 20:
        Wv4 = swv(v4, 20)
        meanV[20:] = Wv4.mean(axis=1)[:m - 20]
        sdV[20:] = Wv4.std(axis=1)[:m - 20]
    stdV = np.maximum(sdV, np.maximum(meanV * 0.10, 1e-6))
    volz = np.clip((v4 - meanV) / stdV, -3.0, 5.0)
    br = np.abs(c4 - o4) / np.maximum(h4 - l4, 1e-9)
    dhi = roll_max_prev(h4, 12)
    dlo = roll_min_prev(l4, 12)
    long_b = (c4 > o4) & (c4 > dhi) & (c4 > e50)
    short_b = (~long_b) & (c4 < o4) & (c4 < dlo) & (c4 < e50)
    core = (j >= 24) & (run >= 4) & (volz >= 1.2) & (br >= 0.5) & (long_b | short_b)
    return dict(core=core, long_b=long_b, short_b=short_b, run=run, volz=volz, a14=a14_last, e50=e50,
                br=br, dhi=dhi, dlo=dlo)


# ----------------------------------------------------------------- генерація кандидатів
def gen_candidates(D, btc, t0b, cs_map, universe, vol_min=2e6, use_vol=True, s1_attempts=(0, 1, 2, 3)):
    """Повертає список кандидатів-сигналів (до портфельних обмежень)."""
    cands = []
    feats = {}
    for sym in universe:
        S = D[sym]
        n = len(S['c'])
        if n < 300:
            continue
        F = alt_1h(S, btc, t0b, cs_map.get(sym, 1.0))
        feats[sym] = F
        t = S['t']
        pos = {int(x): i for i, x in enumerate(t)}   # t -> індекс (для S1)
        # --- T1
        for dirn, mask in ((1, F['up']), (-1, F['dn'])):
            for i in np.flatnonzero(mask):
                if i + 1 >= n:
                    continue
                if use_vol and not (F['turn'][i] >= vol_min):
                    continue
                if t[i + 1] != t[i] + H:
                    continue
                cands.append(dict(sym=sym, strat='T1', d=dirn, i=int(i), h=int(F['ib'][i]),
                                  rank=float(F['t1_rank'][i]), sl=float(F['slT1'][i]),
                                  P=float(S['o'][i + 1]), q0=int(i + 1), mult=2.2, hold=192))
        # --- S1
        A = agg4h(S)
        if A is None:
            continue
        SF = s1_features(A)
        for jj in np.flatnonzero(SF['core']):
            T4c = int(A['t4'][jj]) + 14400            # момент закриття 4H бару
            d0 = 1 if SF['long_b'][jj] else -1
            for k in s1_attempts:
                Tn = T4c + k * H
                i = pos.get(Tn - H)
                if i is None or i + 1 >= n:
                    continue
                if t[i + 1] != t[i] + H:
                    continue
                if not (F['atrPct'][i] <= 0.032 and F['atrPct'][i] >= 0.0035):
                    continue
                if not F['b_valid'][i]:
                    continue
                if d0 == 1 and F['b_bear'][i]:
                    continue
                if d0 == -1 and F['b_bull'][i]:
                    continue
                if use_vol and not (F['turn'][i] >= vol_min):
                    continue
                c1 = S['c'][i]
                sl = float(np.clip(SF['a14'][jj] * 1.45, c1 * 0.0130, c1 * 0.0360))
                cands.append(dict(sym=sym, strat='S1', d=d0, i=int(i), h=int(F['ib'][i]),
                                  rank=100.0 + float(SF['volz'][jj]) + 0.2 * float(SF['run'][jj]),
                                  sl=sl, P=float(S['o'][i + 1]), q0=int(i + 1), mult=2.6, hold=240,
                                  k=int(k), j4=int(jj)))
    return cands, feats


# ----------------------------------------------------------------- симуляція однієї угоди
def trade_sim(S, F, q0, d, E, slDist, mult, hold_bars, mode='auto', kyiv_h=None, slip=0.0,
              tk=0.0002, mk=0.0, honest_pyr_fee=False, pyramid=True):
    """Життєвий цикл угоди після виконання maker-ордера (виконання відбулось у барі q0).
    mode: 'auto' (трейл щогодини, як у журналі додатка), 'awake' (стоп вручну лише у години 08..23 Києва),
          'twice' (лише о 09 і 21), 'never' (стоп не рухається).
    """
    h, l, o, c = S['h'], S['l'], S['o'], S['c']
    atr14 = F['atr14']
    n = len(c)
    sl = E - d * slDist           # стоп за журналом додатка
    slx = sl                       # стоп, фактично виставлений на біржі
    pyr = False
    pyrE = 0.0
    pyr_pending = False
    kind = 'eod'
    X = c[-1]
    qx = n - 1
    for q in range(q0, n):
        if q > q0 and (q - q0) >= hold_bars:
            X = o[q]
            kind = 'time'
            qx = q
            break
        if d == 1:
            if l[q] <= slx:
                X = slx if o[q] > slx else o[q]
                kind = 'stop'
                qx = q
                break
        else:
            if h[q] >= slx:
                X = slx if o[q] < slx else o[q]
                kind = 'stop'
                qx = q
                break
        cur = c[q]
        a = atr14[q]
        if not (a == a):
            a = cur * 0.01
        a = max(a, cur * 0.004)
        cand = cur - d * mult * a
        if (cand > sl * 1.0012) if d == 1 else (cand < sl * 0.9988):
            sl = cand
        if pyramid and not pyr and not pyr_pending:
            closedR = d * (cur - E) / slDist
            if closedR >= 1.8 and d * (sl - E) >= 0:
                pyr_pending = True
        # синхронізація зі стопом на біржі
        if mode == 'auto':
            slx = sl
            ok = True
        elif mode == 'never':
            ok = False
        else:
            lh = kyiv_h[q]
            if isinstance(mode, tuple):
                ok = lh in mode
            else:
                ok = (8 <= lh <= 23) if mode == 'awake' else (lh in (9, 21))
            if ok:
                slx = sl
        if pyr_pending and not pyr and ok:
            pyr = True
            pyrE = cur
    Xs = X * (1.0 - d * slip)
    slFrac = max(slDist / E, 0.005)
    feeR = (mk + tk) / slFrac
    Rm = d * (Xs - E) / slDist - feeR
    Ra = 0.0
    if pyr:
        Ra = 0.5 * (d * (Xs - pyrE) / slDist - feeR)
        if honest_pyr_fee:
            Ra -= 0.5 * tk / slFrac
    return dict(R=Rm + Ra, Rm=Rm, Ra=Ra, pyr=pyr, kind=kind, qx=qx, X=Xs)


def fill_check(S, q0, d, P, strict=0.0005, off=0.0008):
    """maker-ордер на P*(1-off) (LONG) / P*(1+off) (SHORT) з вимогою strict-пробою; TTL = 1 бар."""
    if d == 1:
        E = P * (1.0 - off)
        return E, bool(S['l'][q0] <= E * (1.0 - strict))
    E = P * (1.0 + off)
    return E, bool(S['h'][q0] >= E * (1.0 + strict))
