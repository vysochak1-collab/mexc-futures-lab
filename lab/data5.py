"""Глобальні масиви нових 3-річних даних MEXC (240 монет + BTC) у тому ж вигляді, що й у старій лабораторії lab4/fastsim.
Джерело: candles_1h.parquet (реальні 1H-свічки MEXC, обіг у USD за годину). Усі часи — секунди UTC."""
import sys, os
import paths
sys.path.insert(0, paths.TOOLS)
import numpy as np, pandas as pd
import p4lib as L

DATA = paths.DATA
HR = 3600

MAJ = set("""BTC ETH SOL XRP BNB DOGE ADA TRX AVAX LINK TON SHIB 1000SHIB DOT BCH LTC XLM SUI HBAR UNI AAVE NEAR APT ETC ICP VET PEPE 1000PEPE XMR ATOM FIL ALGO ARB OP MATIC POL""".split())
isM = lambda sym: sym.replace('_USDT', '') in MAJ


def ema(x, n):
    from scipy.signal import lfilter
    a = 2.0 / (n + 1)
    return lfilter([a], [1, -(1 - a)], x, zi=[(1 - a) * x[0]])[0]


def wilder(x, n):
    from scipy.signal import lfilter
    a = 1.0 / n
    return lfilter([a], [1, -(1 - a)], x, zi=[(1 - a) * x[0]])[0]


def atr_w(h, l, c, n=14):
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return wilder(tr, n)


def rmax(x, n): return pd.Series(x).rolling(n, min_periods=n).max().values
def rmin(x, n): return pd.Series(x).rolling(n, min_periods=n).min().values
def rmean(x, n): return pd.Series(x).rolling(n, min_periods=n).mean().values
def rstd(x, n): return pd.Series(x).rolling(n, min_periods=n).std(ddof=0).values


def shift(x, k):
    y = np.full(len(x), np.nan)
    if k > 0: y[k:] = x[:-k]
    else: y[:k] = x[-k:]
    return y


_c = pd.read_parquet(f'{DATA}/candles_1h.parquet')
_c['symbol'] = _c['symbol'].astype(str)
_c = _c.sort_values(['symbol', 't'], kind='stable').reset_index(drop=True)
_names = sorted(set(_c['symbol']))
UNI = [s for s in _names if s != 'BTC_USDT']
SYMS = UNI + ['BTC_USDT']
SID = {s: i for i, s in enumerate(SYMS)}
OFF = np.zeros(len(SYMS) + 1, dtype=np.int64)
_T, _O, _H, _L, _C, _A, _TV, _TURN = [], [], [], [], [], [], [], []
_g = {k: v for k, v in _c.groupby('symbol', sort=False)}
for i, s in enumerate(SYMS):
    g = _g[s]
    t = g['t'].to_numpy(np.int64)
    o, h, l, c = [g[x].to_numpy(np.float64) for x in ('open', 'high', 'low', 'close')]
    tv = g['turnover_usd'].to_numpy(np.float64)
    idx = ((t - t[0]) // HR).astype(np.int64)
    dense = np.zeros(idx[-1] + 1); dense[idx] = tv
    cs_ = np.concatenate([[0.0], np.cumsum(dense)])
    turn24 = cs_[idx + 1] - cs_[np.maximum(idx - 23, 0)]
    _T.append(t); _O.append(o); _H.append(h); _L.append(l); _C.append(c); _A.append(atr_w(h, l, c, 14)); _TV.append(tv); _TURN.append(turn24)
    OFF[i + 1] = OFF[i] + len(t)
GT, GO, GH, GL, GC, GA, GTV, GTURN = [np.ascontiguousarray(np.concatenate(x)) for x in (_T, _O, _H, _L, _C, _A, _TV, _TURN)]
NG = len(GT)
del _c, _g

# --- режим BTC (як у старій лабораторії: p4lib.btc_context на 1H BTC) ---
_b = SID['BTC_USDT']
_a, _e = OFF[_b], OFF[_b + 1]
t0b = int(GT[_a])
B = L.btc_context(GO[_a:_e], GH[_a:_e], GL[_a:_e], GC[_a:_e])
NB = len(B['bull'])
_ib = (GT - t0b) // HR
_ibp = _ib - 1                      # режим BTC, відомий ДО відкриття бара (попередня закрита година)
_okp = (_ibp >= 0) & (_ibp < NB); _ibpc = np.clip(_ibp, 0, NB - 1)
GBULLP = np.where(_okp, B['bull'][_ibpc], False)
GBEARP = np.where(_okp, B['bear'][_ibpc], False)
MAJID = np.array([isM(s) for s in SYMS])


def loc(sid): return OFF[sid], OFF[sid + 1]


def agg_hours(sid, hrs=4):
    a, b = loc(sid)
    t = GT[a:b]; o = GO[a:b]; h = GH[a:b]; l = GL[a:b]; c = GC[a:b]; tv = GTV[a:b]
    g = t // (hrs * HR)
    chg = np.flatnonzero(np.diff(g)) + 1
    st = np.r_[0, chg]; en = np.r_[chg, len(t)] - 1
    ok = ((en - st + 1) == hrs) & ((t[en] - t[st]) == (hrs - 1) * HR)
    return dict(t=t[st][ok], o=o[st][ok], h=np.maximum.reduceat(h, st)[ok], l=np.minimum.reduceat(l, st)[ok],
                c=c[en][ok], tv=np.add.reduceat(tv, st)[ok], end=en[ok])


_F4 = {}
def f4(sid):
    if sid in _F4: return _F4[sid]
    r = agg_hours(sid, 4)
    c, h, l = r['c'], r['h'], r['l']
    r['atr'] = atr_w(h, l, c, 14)
    for n in (20, 50, 100, 200): r['e%d' % n] = ema(c, n)
    tv = r['tv']; bm = shift(rmean(tv, 42), 1); bs = shift(rstd(tv, 42), 1)
    r['vz'] = (tv - bm) / np.maximum(bs, 1e-9)
    _F4[sid] = r
    return r


if __name__ == '__main__':
    print('монет', len(UNI), 'барів', NG, 'BTC барів', NB, 'bull частка %.3f bear %.3f' % (B['bull'].mean(), B['bear'].mean()))
    print('перший/останній час BTC', t0b, GT[_e - 1])
    print('мажори в наборі:', int(MAJID[:-1].sum()), [s for s in UNI if isM(s)][:40])
