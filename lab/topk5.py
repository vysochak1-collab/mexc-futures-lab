"""Точкова за часом вибірка найліквідніших монет: ранг за 30-денним середнім добовим оборотом, відомим на початок доби (як у lab4/topk.py)."""
import numpy as np, pandas as pd
import data5 as D
from data5 import GT, GTV, loc, SYMS
DAY0 = int(GT.min() // 86400); ND = int(GT.max() // 86400) - DAY0 + 1
NS = len(SYMS)
TVD = np.zeros((NS, ND))
for sid in range(NS):
    a, b = loc(sid); d = (GT[a:b] // 86400 - DAY0).astype(np.int64)
    TVD[sid] = np.bincount(d, weights=GTV[a:b], minlength=ND)
R30 = pd.DataFrame(TVD.T).rolling(30, min_periods=20).mean().shift(1).values.T
R30 = np.nan_to_num(R30, nan=0.0)
RANK = (-R30).argsort(axis=0).argsort(axis=0)
def top_mask(K): return (RANK < K) & (R30 > 0)
_TM = {}
def in_topk(sid, q0, K):
    if K not in _TM: _TM[K] = top_mask(K)
    day = (GT[q0] // 86400 - DAY0).astype(np.int64)
    return _TM[K][sid, day]
