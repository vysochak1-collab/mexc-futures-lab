"""Тест збігу: сканер (чистий numpy, як у користувача) vs лабораторний генератор сигналів Q2* на тих самих 3-річних даних."""
import sys, numpy as np, pandas as pd
import paths
sys.path.insert(0, paths.SCANNER)
import data5 as D, q1lib as Q, topk5 as TK, q2_run
import q2_scanner as S

# 1) режим BTC: сканер vs p4lib
b = D.SID['BTC_USDT']; a, e = D.loc(b)
bull, bear = S.btc_regime(D.GC[a:e])
print('BTC bear збігається з p4lib:', bool((bear == D.B['bear']).all()), '| bull:', bool((bull == D.B['bull']).all()))
# 2) сигнали Q2*: сканер на всіх монетах (241 з BTC), топ-10 за R30
day0 = int(D.GT.min() // 86400); nd = int(D.GT.max() // 86400) - day0 + 1
tvd = np.vstack([S.daily_turnover(D.GT[D.loc(i)[0]:D.loc(i)[1]], D.GTV[D.loc(i)[0]:D.loc(i)[1]], day0, nd) for i in range(len(D.SYMS))])
R30 = S.r30_matrix(tvd)
rank = (-R30).argsort(axis=0).argsort(axis=0)
mine = set(); n_all = 0
for sid in range(len(D.SYMS)):
    a, e = D.loc(sid)
    t, o, h, l, c, amt = D.GT[a:e], D.GO[a:e], D.GH[a:e], D.GL[a:e], D.GC[a:e], D.GTV[a:e]
    r = S.signals_coin(t, o, h, l, c, amt)
    ks = np.flatnonzero(r['sig'])
    if not len(ks): continue
    t24 = S.turn24_series(t, amt)
    for k in ks:
        end = r['end'][k]; q = end + 1
        if q >= len(t) or t[q] != t[end] + 3600: continue
        if t24[end] < S.MINT: continue
        ib = (int(t[end]) - D.t0b) // 3600
        if bear[ib]: continue
        day = int(t[q] // 86400 - day0)
        if not ((rank[sid, day] < S.K_TOP) and (R30[sid, day] > 0)): continue
        mine.add((sid, int(t[end])))
sig = q2_run.gen_q2()
lab = set((int(s), int(D.GT[q])) for s, q in zip(sig['sid'], sig['qs']))
inter = mine & lab
print(f'сигналів: сканер {len(mine)}, лабораторія {len(lab)}, спільних {len(inter)}; лише у сканері {len(mine - lab)}, лише в лабораторії {len(lab - mine)}')
if mine - lab: print('приклади лише у сканері:', [(D.SYMS[s], pd.to_datetime(t, unit="s")) for s, t in sorted(mine - lab)[:5]])
if lab - mine: print('приклади лише в лабораторії:', [(D.SYMS[s], pd.to_datetime(t, unit="s")) for s, t in sorted(lab - mine)[:5]])
