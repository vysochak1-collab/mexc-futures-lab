"""H1: чи залежить результат Q1* (і S1) від ширини пробоїв униз на момент сигналу? Групи за терцилями/порогами, по роках."""
import sys, os
import paths
import numpy as np, pandas as pd
sys.argv = ['x', f'{paths.WORK}/out_q1', paths.DATA, paths.RES]
sys.path.insert(0, paths.TOOLS)
import analyze_v281 as A
import data5 as D, q1lib as Q, breadth5 as BR

sig = Q.gen_breakout(N=30, vzmin=1.5, d=-1, gate='btc', incl_maj=False)
sg = pd.DataFrame(dict(sym=[D.SYMS[int(s)].replace('_', '') for s in sig['sid']], sigTime=(D.GT[sig['qs']] + 3660) * 1000,
                       brk=BR.at_t4(sig['t4'], BR.BRK), below=BR.at_t4(sig['t4'], BR.BELOW)))
bins = [-1, 0.03, 0.06, 0.10, 1.01]
labs = ['<3%', '3–6%', '6–10%', '≥10%']
for sc in ['market_normal', 'realistic']:
    A.OUT = f'{paths.WORK}/out_q1'
    d = A.load(sc); u = A.dedupe(d[d.turn24 >= 2e6]); u = u[u.engine == 'Q1_SHORT_BO']
    m = u.merge(sg, on=['sym', 'sigTime'], how='left')
    m['gb'] = pd.cut(m.brk, bins, labels=labs)
    print('=' * 20, sc, 'Q1* n=', len(m), 'без brk:', m.brk.isna().sum())
    for y, g in list(m.groupby('year')) + [('усі', m)]:
        parts = []
        for lb in labs:
            x = g[g.gb == lb]
            parts.append(f'{lb}: n={len(x):4d} avgR={x.Rnet.mean():+.3f}' if len(x) else f'{lb}: —')
        print(f'  {y}: ' + ' | '.join(parts))
    # те саме для below-EMA50
    m['gb2'] = pd.cut(m.below, [-1, 0.5, 0.75, 0.9, 1.01], labels=['<50%', '50–75%', '75–90%', '≥90%'])
    for y, g in list(m.groupby('year')) + [('усі', m)]:
        parts = []
        for lb in ['<50%', '50–75%', '75–90%', '≥90%']:
            x = g[g.gb2 == lb]
            parts.append(f'{lb}: n={len(x):4d} avgR={x.Rnet.mean():+.3f}' if len(x) else f'{lb}: —')
        print(f'  [нижче EMA50] {y}: ' + ' | '.join(parts))
