"""Q1 (шорт-пробій 4H на неосновних монетах) на нових даних + порт симулятора реплею v28.1 (hsim.c).
Сценарії виконання — ті самі, що в реплеї застосунку (Harness.kt): app_optimistic, realistic, tiered_stress, market_normal, market_stress."""
import ctypes
import numpy as np, pandas as pd
import paths
import data5 as D
from data5 import GT, GO, GH, GL, GC, GA, GTURN, OFF, SYMS, UNI, loc, f4, shift, rmax, rmin, MAJID

lib = ctypes.CDLL(paths.build_lib('hsim'))     # C-симулятор збирається в work/ при першому імпорті
_p = np.ctypeslib.ndpointer
lib.hsim.argtypes = [ctypes.c_int, _p(np.int64), _p(np.int64), _p(np.int64), _p(np.int32), _p(np.float64), _p(np.float64), _p(np.float64), _p(np.float64),
                     _p(np.int32), _p(np.int32), _p(np.float64), _p(np.float64), _p(np.int64), _p(np.float64), _p(np.float64), _p(np.float64), _p(np.float64),
                     _p(np.int64), _p(np.float64), _p(np.int32), _p(np.int64)]
lib.hsim.restype = None

TK = 0.0002   # комісія тейкера MEXC у моделі застосунку (мейкер 0)

# ---------------- сценарії виконання (1:1 з Harness.kt) ----------------
def _tier(t, hi, mid, lo2, lo):
    return np.where(t >= 20e6, hi, np.where(t >= 5e6, mid, np.where(t >= 2e6, lo2, lo)))

SCENS = {
    'app_optimistic': dict(market=False, fillpen=lambda t: 0.0005 + 0 * t, stopslip=lambda t: 0.0 * t, es=lambda t: 0.0 * t),
    'realistic':      dict(market=False, fillpen=lambda t: 0.0015 + 0 * t, stopslip=lambda t: 0.0005 + 0 * t, es=lambda t: 0.0 * t),
    'tiered_stress':  dict(market=False, fillpen=lambda t: 0.0015 + 0 * t, stopslip=lambda t: _tier(t, 0.0005, 0.0010, 0.0020, 0.0040), es=lambda t: 0.0 * t),
    'market_normal':  dict(market=True, fillpen=lambda t: 0.0 * t, stopslip=lambda t: 0.0005 + 0 * t, es=lambda t: 0.0003 + 0 * t),
    'market_stress':  dict(market=True, fillpen=lambda t: 0.0 * t,
                           stopslip=lambda t: np.where(t >= 20e6, 0.0010, np.where(t >= 5e6, 0.0020, 0.0040)),
                           es=lambda t: np.where(t >= 20e6, 0.0005, np.where(t >= 5e6, 0.0010, 0.0020))),
}


def simulate(sig, sc, maxh=240, trmult=2.6, start_R=-1e9, maker_mult=0.0008, tk=TK, arrays_only=False):
    """sig: dict(qs, sid, d, dist, turn24, rank) -> DataFrame угод у форматі CSV реплею (engine='Q1_SHORT_BO' задає виклик через sig['engine'])."""
    S = SCENS[sc]
    qs = np.asarray(sig['qs'], np.int64); n = len(qs)
    d = np.asarray(sig['d'], np.int32); sid = np.asarray(sig['sid'], np.int64)
    tn = np.asarray(sig['turn24'], np.float64)
    q = qs + 1
    gend = (OFF[sid + 1] - 1).astype(np.int64); gst = OFF[sid].astype(np.int64)
    ok0 = q <= gend
    qq = np.where(ok0, q, qs)
    o_nxt = GO[qq]
    mk_maker = o_nxt * (1.0 - d * maker_mult)            # лонг: нижче ринку, шорт: вище ринку
    sl0 = mk_maker * (1.0 - d * np.asarray(sig['dist']))
    es = S['es'](tn)
    mk = o_nxt * (1.0 + d * es) if S['market'] else mk_maker
    fp = S['fillpen'](tn) * np.ones(n); ss = S['stopslip'](tn) * np.ones(n)
    j = np.zeros(n, np.int64); px = np.zeros(n); reason = np.zeros(n, np.int32); be = np.zeros(n, np.int64)
    lib.hsim(n, np.ascontiguousarray(qs), np.ascontiguousarray(gst), np.ascontiguousarray(gend), np.ascontiguousarray(d), np.ascontiguousarray(mk),
             np.ascontiguousarray(sl0), np.ascontiguousarray(fp), np.ascontiguousarray(ss), np.full(n, 1 if S['market'] else 0, np.int32),
             np.full(n, maxh, np.int32), np.full(n, trmult, np.float64), np.full(n, start_R, np.float64), GT, GO, GH, GL, GC, j, px, reason, be)
    rd = np.maximum(np.abs(mk - sl0), mk * 0.005); slf = np.maximum(rd / mk, 0.005)
    gross = np.where(d > 0, (px - mk) / rd, (mk - px) / rd)
    fee = tk / slf + (tk / slf if S['market'] else 0.0)
    R = gross - fee
    pct = (np.where(d > 0, (px - mk) / mk, (mk - px) / mk) - tk - (tk if S['market'] else 0.0)) * 100.0
    filled = (reason != 5) & (reason != 6)
    R = np.where(filled, R, 0.0); pct = np.where(filled, pct, 0.0)
    if arrays_only:
        return dict(qs=qs, sid=sid, R=R, filled=filled, j=j, reason=reason)
    T = GT[qq]                                              # відкриття бару входу, с
    sigT = (GT[qs] + 3600 + 60) * 1000                      # як nowMs у реплеї, мс
    fillT = np.where(filled, (T + (60 if S['market'] else 1800)) * 1000, 0)
    exitT = np.where(filled, (GT[j] + 3600) * 1000, (T + 3600) * 1000)
    holdH = np.where(filled, (exitT - fillT) / 3.6e6, 0.0)
    name = {0: 'SL_SAMEBAR', 1: 'SL', 2: 'TRAIL', 3: 'TRAIL_BE+', 4: 'TIME', 5: 'UNFILLED', 6: 'OPEN'}
    df = pd.DataFrame(dict(sym=[SYMS[int(s)].replace('_', '') for s in sid], engine=sig.get('engine', 'Q1_SHORT_BO'),
                           dir=np.where(d > 0, 'LONG', 'SHORT'), sigTime=sigT, rank=np.asarray(sig['rank'], float), filled=filled,
                           fillTime=fillT, exitTime=exitT, beTime=np.where(be >= 0, be * 1000, 0), R=R, pct=pct,
                           reason=[name[int(r)] for r in reason], slPct=np.abs(mk - sl0) / mk, pyr=False, pyrTime=0, holdH=holdH,
                           entry=mk, sl=sl0, exitPx=np.where(filled, px, 0.0), turn24=tn, fundBps=0.0))
    df = df[reason != 6].reset_index(drop=True)             # відкриті в кінці даних відкидаємо, як у реплеї
    return df


# ---------------- сигнали Q1 (4H-пробій) ----------------
def gen_breakout(N=30, vzmin=1.5, d=-1, gate='btc', incl_maj=False, minturn=2e6, lag=0, k_atr=1.45, dist_lo=0.013, dist_hi=0.036,
                 ema_n=50, sig_start=210, sids=None, extra=None):
    """Сигнал на закритті 4H-свічки: close < min(low, N попередніх 4H) та close < EMA50(4H) та z-оцінка обігу 4H ≥ vzmin (для d=-1).
    Для d=+1 дзеркально. Вхід — наступна 1H-свічка. Повертає dict масивів (qs = глобальний індекс останньої 1H-свічки сигналу)."""
    out = dict(qs=[], sid=[], d=[], dist=[], turn24=[], rank=[], t4=[])
    rng = range(len(UNI)) if sids is None else sids
    for sid in rng:
        if (not incl_maj) and MAJID[sid]: continue
        r = f4(sid); c, h, l, atr = r['c'], r['h'], r['l'], r['atr']
        if len(c) < N + 60: continue
        e = r['e%d' % ema_n]
        if d < 0:
            loN = shift(rmin(l, N), 1)
            sig = (c < loN) & (c < e) & (r['vz'] >= vzmin) & ~np.isnan(loN)
        else:
            hiN = shift(rmax(h, N), 1)
            sig = (c > hiN) & (c > e) & (r['vz'] >= vzmin) & ~np.isnan(hiN)
        sig[:sig_start] = False
        ks = np.flatnonzero(sig)
        if len(ks) == 0: continue
        a, b = loc(sid)
        end = r['end'][ks]; q0l = end + 1
        ok = q0l < (b - a)
        qg = a + end
        q0g = a + np.minimum(q0l, b - a - 1)
        ok &= (GT[q0g] == GT[qg] + 3600)
        ok &= GTURN[qg - lag] >= minturn
        ks, qg, q0g = ks[ok], qg[ok], q0g[ok]
        if len(ks) == 0: continue
        if gate == 'btc':
            m = ~D.GBULLP[q0g] if d < 0 else ~D.GBEARP[q0g]
        elif gate == 'strict':
            m = D.GBEARP[q0g] if d < 0 else D.GBULLP[q0g]
        elif gate == 'none':
            m = np.ones(len(ks), bool)
        else:
            m = gate(d, q0g)
        if extra is not None: m &= extra(sid, ks, qg, q0g)
        ks, qg = ks[m], qg[m]
        if len(ks) == 0: continue
        dist = np.clip(k_atr * atr[ks] / c[ks], dist_lo, dist_hi)
        out['qs'] += list(qg); out['sid'] += [sid] * len(ks); out['d'] += [d] * len(ks); out['dist'] += list(dist)
        out['turn24'] += list(GTURN[qg]); out['rank'] += list(r['vz'][ks]); out['t4'] += list(r['t'][ks])
    return {k: np.asarray(v) for k, v in out.items()}
