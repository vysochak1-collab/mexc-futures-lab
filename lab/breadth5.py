"""Ширина ринку на сітці 4H (відома на момент закриття 4H-свічки, без підгляду):
 brk   — частка ліквідних монет (обіг24 ≥ $2M), у яких 4H-закриття нижче мінімуму попередніх 30 4H-свічок
 below — частка ліквідних монет із закриттям 4H нижче EMA50(4H)"""
import numpy as np
import data5 as D
from data5 import f4, shift, rmin, GT, GTURN, loc, UNI, MAJID

T0 = int(D.GT[D.OFF[D.SID['BTC_USDT']]]) // (4 * 3600)
NB4 = (int(D.GT[-1]) // (4 * 3600)) - T0 + 2
brk = np.zeros(NB4); below = np.zeros(NB4); act = np.zeros(NB4)
for sid in range(len(UNI)):
    r = f4(sid); a, b = loc(sid)
    c, l = r['c'], r['l']
    lo30 = shift(rmin(l, 30), 1)
    liq = GTURN[a + r['end']] >= 2e6
    ok = liq & ~np.isnan(lo30)
    ix = (r['t'] // (4 * 3600)) - T0
    np.add.at(act, ix[ok], 1.0)
    np.add.at(brk, ix[ok & (c < lo30)], 1.0)
    np.add.at(below, ix[ok & (c < r['e50'])], 1.0)
BRK = np.where(act >= 30, brk / np.maximum(act, 1), np.nan)
BELOW = np.where(act >= 30, below / np.maximum(act, 1), np.nan)
ACT = act

def at_t4(t4_sec, arr=BRK):
    """значення на 4H-свічці з часом початку t4_sec (сек)"""
    ix = (np.asarray(t4_sec) // (4 * 3600)) - T0
    return arr[ix]

if __name__ == '__main__':
    import pandas as pd
    ts = (np.arange(NB4) + T0) * 4 * 3600
    s = pd.Series(BRK, index=pd.to_datetime(ts, unit='s'))
    print('breakdown-breadth: середнє %.3f, квантилі 10/50/90: %s' % (np.nanmean(BRK), np.round(np.nanquantile(BRK, [.1, .5, .9]), 3)))
    print('below-EMA50: середнє %.3f квантилі: %s' % (np.nanmean(BELOW), np.round(np.nanquantile(BELOW, [.1, .5, .9]), 3)))
    print(s.resample('QE').mean().round(3).to_string())
