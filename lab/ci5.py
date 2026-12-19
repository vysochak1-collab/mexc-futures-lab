"""Довірчі інтервали середнього R для Q1* і Q2* (блоковий бутстреп за тижнями, 5000 вибірок) на нових даних, з урахуванням фандингу."""
import sys, numpy as np, pandas as pd
import paths
sys.argv = ['x', f'{paths.WORK}/out_q1', paths.DATA, paths.RES]
sys.path.insert(0, paths.TOOLS)
import analyze_v281 as A

def block_ci(df, col='Rnet', B=5000, L=2, seed=3):
    """сума R за тижнями входу -> блокові вибірки тижнів; повертає 90% інтервал середнього R"""
    wk = (df.sigTime // 1000 // (7 * 86400)).astype(int)
    g = df.groupby(wk)[col].agg(['sum', 'count']); s = g['sum'].to_numpy(); c = g['count'].to_numpy()
    n = len(s); nb = int(np.ceil(n / L)); rng = np.random.default_rng(seed); out = np.empty(B)
    for b in range(B):
        st = rng.integers(0, n - L + 1, nb); idx = (st[:, None] + np.arange(L)[None, :]).ravel()[:n]
        out[b] = s[idx].sum() / c[idx].sum()
    return np.quantile(out, .05), np.quantile(out, .95), (out <= 0).mean()

rows = []
for eng, dr in [('Q1_SHORT_BO', f'{paths.WORK}/out_q1'), ('Q2_LONG_TOP10', f'{paths.WORK}/out_q2')]:
    for sc in ('app_optimistic', 'realistic', 'tiered_stress', 'market_normal', 'market_stress'):
        A.OUT = dr; d = A.load(sc); u = A.dedupe(d[d.turn24 >= 2e6]); u = u[(u.engine == eng) & u.filled]
        lo, hi, p = block_ci(u)
        r = dict(engine=eng, scen=sc, n=len(u), avgR=u.Rnet.mean(), lo=lo, hi=hi, p_le0=p)
        for y in (2024, 2025, 2026):
            x = u[u.year == y]; r[f'avgR{y}'] = x.Rnet.mean(); r[f'n{y}'] = len(x)
        rows.append(r)
df = pd.DataFrame(rows); df.to_csv(f'{paths.RES}/ci_q1_q2.csv', index=False)
print(df.round(3).to_string())
