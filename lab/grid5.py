"""Сітки параметрів Q1* і Q2* на нових даних: показати ВСІ варіанти (не лише обраний), по роках, у двох сценаріях виконання."""
import sys, itertools, numpy as np, pandas as pd
import paths
import data5 as D, q1lib as Q, topk5 as TK, placebo5 as P

def yr_of(qs):
    return pd.to_datetime(D.GT[qs], unit='s', utc=True).year.to_numpy()

def eval_sig(sig, sc, **kw):
    r = Q.simulate(sig, sc, arrays_only=True, **kw)
    keep = P.nonoverlap_arrays(r) & r['filled']
    R = r['R'][keep]; y = yr_of(r['qs'][keep])
    row = dict(n=len(R), avgR=R.mean() if len(R) else np.nan, sumR=R.sum())
    for yy in (2024, 2025, 2026):
        m = y == yy
        row[f'n{yy}'] = int(m.sum()); row[f'avgR{yy}'] = R[m].mean() if m.any() else np.nan
    return row

def gen_q2(K, N, vz, trail=2.6):
    sig = Q.gen_breakout(N=N, vzmin=vz, d=+1, gate='btc', incl_maj=True, sids=range(len(D.SYMS)), extra=lambda sid, ks, qg, q0g: TK.in_topk(sid, q0g, K))
    return sig

rows = []
for K, N, vz in itertools.product((5, 10, 20), (20, 30, 42), (0.0, 1.0, 1.5)):
    sig = gen_q2(K, N, vz)
    for tr in (2.0, 2.6, 3.2):
        for sc in ('market_normal', 'realistic'):
            rows.append(dict(strategy='Q2', K=K, N=N, vz=vz, trail=tr, maj='-', scen=sc, **eval_sig(sig, sc, trmult=tr)))
for N, vz, maj in itertools.product((20, 30, 42), (1.0, 1.5, 2.0), (False, True)):
    sig = Q.gen_breakout(N=N, vzmin=vz, d=-1, gate='btc', incl_maj=maj)
    for tr in (2.0, 2.6, 3.2):
        for sc in ('market_normal', 'realistic'):
            rows.append(dict(strategy='Q1', K=0, N=N, vz=vz, trail=tr, maj='incl' if maj else 'excl', scen=sc, **eval_sig(sig, sc, trmult=tr)))
df = pd.DataFrame(rows); df.to_csv(f'{paths.RES}/grid_q1_q2.csv', index=False)
for st in ('Q2', 'Q1'):
    g = df[df.strategy == st]
    print('=' * 10, st, 'варіантів (з двома сценаріями):', len(g))
    for sc in ('market_normal', 'realistic'):
        x = g[g.scen == sc]
        print(f'  {sc}: avgR>0: {(x.avgR > 0).mean()*100:.0f}% варіантів; медіана avgR {x.avgR.median():+.3f} [мін {x.avgR.min():+.3f}, макс {x.avgR.max():+.3f}];'
              f' avgR 2024>0: {(x.avgR2024 > 0).mean()*100:.0f}%  2025>0: {(x.avgR2025 > 0).mean()*100:.0f}%  2026>0: {(x.avgR2026 > 0).mean()*100:.0f}%')
        print('     медіана по роках: 2024 %+.3f  2025 %+.3f  2026 %+.3f' % (x.avgR2024.median(), x.avgR2025.median(), x.avgR2026.median()))
