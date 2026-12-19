"""Перевірка порту симулятора: відтворити угоди S1 із реплею застосунку (Kotlin) п'ятьма сценаріями."""
import numpy as np, pandas as pd, sys
import paths
import data5 as D, q1lib as Q
sg = pd.read_csv(f'{paths.S1TRADES}/signals.csv')
s1 = sg[sg.engine == 'S1_SHORT'].reset_index(drop=True)
symid = {s.replace('_USDT', ''): i for i, s in enumerate(D.SYMS)}
qs = np.zeros(len(s1), np.int64); sid = np.zeros(len(s1), np.int64)
for sym, g in s1.groupby('sym'):
    i = symid[sym]; a, b = D.loc(i)
    tb = g.sigTime.to_numpy() // 1000 - 3660
    idx = a + np.searchsorted(D.GT[a:b], tb)
    assert (D.GT[idx] == tb).all()
    qs[g.index] = idx; sid[g.index] = i
dist = s1.sl.to_numpy() / s1.makerEntry.to_numpy() - 1
sig = dict(qs=qs, sid=sid, d=np.full(len(s1), -1), dist=dist, turn24=s1.turn24.to_numpy(), rank=s1['rank'].to_numpy(), engine='S1_SHORT')
for sc in Q.SCENS:
    mine = Q.simulate(sig, sc)
    ref = pd.read_csv(f'{paths.S1TRADES}/trades_{sc}.csv'); ref = ref[ref.engine == 'S1_SHORT']
    m = mine.merge(ref, on=['sym', 'sigTime'], suffixes=('', '_k'))
    nref = len(ref); nm = len(mine)
    same_fill = (m.filled == m.filled_k.astype(bool)).mean()
    f = m[m.filled & m.filled_k.astype(bool)]
    same_exit = (f.exitTime == f.exitTime_k).mean(); same_reason = (f.reason == f.reason_k).mean()
    nopyr = f[~f.pyr_k.astype(bool)]
    dR = (nopyr.R - nopyr.R_k).abs().max()
    print(f'{sc:15s} угод Kotlin={nref} мій порт={nm} збіг(sym,sigTime)={len(m)} | однакове заповнення {same_fill*100:.3f}% | час виходу {same_exit*100:.3f}% | причина {same_reason*100:.3f}% | макс|ΔR| (без піраміди, n={len(nopyr)}) = {dR:.2e}')

# діагностика розбіжностей часу виходу (сценарій realistic)
mine = Q.simulate(sig, 'realistic')
ref = pd.read_csv(f'{paths.S1TRADES}/trades_realistic.csv'); ref = ref[ref.engine == 'S1_SHORT']
m = mine.merge(ref, on=['sym', 'sigTime'], suffixes=('', '_k'))
f = m[m.filled & m.filled_k.astype(bool)]
bad = f[f.exitTime != f.exitTime_k]
print('розбіжностей часу виходу:', len(bad))
print(bad[['sym','sigTime','reason','reason_k','exitTime','exitTime_k','R','R_k','pyr_k']].head(6).to_string())
