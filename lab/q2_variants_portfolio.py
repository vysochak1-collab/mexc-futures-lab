"""Стійкість приросту S1+Q2 до вибору параметрів Q2: 10 випадкових варіантів із сітки (не обраний), портфель за правилами застосунку."""
import os, sys, itertools, numpy as np, pandas as pd
import paths
import combo_run as C
import data5 as D, q1lib as Q, topk5 as TK
A = C.A; SC5 = C.SC5
A.ASYM['Q2_LONG_TOP10'] = 0.85; A.ASYM['Q1_SHORT_BO'] = 1.0
grid = list(itertools.product((5, 10, 20), (20, 30, 42), (0.0, 1.0, 1.5), (2.0, 2.6, 3.2)))
rng = np.random.default_rng(2026)
pick = [grid[i] for i in rng.choice(len(grid), 10, replace=False)]
base = {}
A.OUT = C.ALL
dS = {}
for sc in SC5:
    k = pd.read_csv(f'{paths.S1TRADES}/trades_{sc}.csv'); k = k[k.engine == 'S1_SHORT']
    f, curve, eq = None, None, None
    os.makedirs(f'{paths.WORK}/out_tmp', exist_ok=True)
rows = []
for (K, N, vz, tr) in pick:
    sig = Q.gen_breakout(N=N, vzmin=vz, d=+1, gate='btc', incl_maj=True, sids=range(len(D.SYMS)), extra=lambda sid, ks, qg, q0g, K=K: TK.in_topk(sid, q0g, K))
    sig['engine'] = 'Q2_LONG_TOP10'
    for sc in SC5:
        k = pd.read_csv(f'{paths.S1TRADES}/trades_{sc}.csv'); k = k[k.engine == 'S1_SHORT']
        q = Q.simulate(sig, sc, trmult=tr)
        pd.concat([k, q], ignore_index=True).sort_values('sigTime', kind='stable').to_csv(f'{paths.WORK}/out_tmp/trades_x.csv', index=False)
        import shutil; shutil.copy(f'{paths.WORK}/out_tmp/trades_x.csv', f'{paths.WORK}/out_tmp/trades_{sc}.csv')
        A.OUT = f'{paths.WORK}/out_tmp'
        d = A.load(sc)
        f1, c1, e1 = A.portfolio(d, False, engines=['S1_SHORT']); s1 = A.portfolio_summary(f1, c1, e1)
        f2, c2, e2 = A.portfolio(d, False, engines=['S1_SHORT', 'Q2_LONG_TOP10']); s2 = A.portfolio_summary(f2, c2, e2)
        r26 = sum(a['R'] for a in f2 if a['year'] == 2026) - sum(a['R'] for a in f1 if a['year'] == 2026)
        rows.append(dict(K=K, N=N, vz=vz, trail=tr, scen=sc, S1=s1['sumR'], S1Q2=s2['sumR'], gain=s2['sumR'] - s1['sumR'], gain2026=r26, ddS1=s1['mdd'], ddS1Q2=s2['mdd']))
df = pd.DataFrame(rows); df.to_csv(f'{paths.RES}/q2_variants_portfolio.csv', index=False)
print('приріст ΣR (S1+Q2 мінус S1) за 3 роки, 10 випадкових варіантів Q2:')
t = df.pivot_table(index=['K', 'N', 'vz', 'trail'], columns='scen', values='gain').round(0)[SC5]
print(t.to_string()); print('частка варіантів із приростом >0 за сценаріями:', (t > 0).mean().round(2).to_dict()); print('медіана приросту:', t.median().round(0).to_dict())
print('медіана приросту 2026:', df.pivot_table(index=['K', 'N', 'vz', 'trail'], columns='scen', values='gain2026').median().round(0).to_dict())
