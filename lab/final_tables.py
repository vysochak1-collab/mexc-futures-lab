"""Підсумкові таблиці: набори двигунів за правилами застосунку, чутливість до ризику на угоду, бутстреп приросту S1+Q2 над S1."""
import sys, json, numpy as np, pandas as pd
import paths
import combo_run as C, combo2_run as C2
A = C.A; SC5 = C.SC5

SETS = {'S1': ['S1_SHORT'], 'S1+FLAG': ['S1_SHORT', 'FLAG_CONT_4H'], 'S1+Q2': ['S1_SHORT', 'Q2_LONG_TOP10'],
        'S1+FLAG+Q2': ['S1_SHORT', 'FLAG_CONT_4H', 'Q2_LONG_TOP10'], 'S1+Q1+Q2': ['S1_SHORT', 'Q1_SHORT_BO', 'Q2_LONG_TOP10'], 'S1+Q1': ['S1_SHORT', 'Q1_SHORT_BO'],
        'v28.1 повний': ['S1_SHORT', 'FLAG_CONT_4H', 'B2_FLUSH_TOP60']}

def block_boot(x, B=5000, L=4, seed=7):
    rng = np.random.default_rng(seed); n = len(x); nb = int(np.ceil(n / L)); out = np.empty(B)
    for b in range(B):
        st = rng.integers(0, n - L + 1, nb); idx = (st[:, None] + np.arange(L)[None, :]).ravel()[:n]
        out[b] = x[idx].sum()
    return out

def weekly(f, t0, nw):
    w = np.zeros(nw)
    for a in f:
        k = int((a['exitT'] / 1000 - t0) // (7 * 86400))
        if 0 <= k < nw: w[k] += a['R']
    return w

if __name__ == '__main__':
    C2.build()
    A.ASYM['Q1_SHORT_BO'] = 1.0; A.ASYM['Q2_LONG_TOP10'] = 0.85
    A.OUT = C.ALL
    t0 = 1702944000; nw = 160
    rows = []; boots = []
    for sc in SC5:
        d = A.load(sc)
        port = {}
        for name, eng in SETS.items():
            for comp in (False, True):
                f, curve, eq = A.portfolio(d, comp, engines=eng)
                s = A.portfolio_summary(f, curve, eq)
                yr = {y: sum(a['R'] for a in f if a['year'] == y) for y in (2024, 2025, 2026)}
                ny = {y: sum(1 for a in f if a['year'] == y) for y in (2024, 2025, 2026)}
                rows.append(dict(scen=sc, set=name, compounding=comp, n=s['n'], avgR=s['avgR'], pf=s['pf'], sumR=s['sumR'], end=s['end'], maxDD=s['mdd'],
                                 R2024=yr[2024], R2025=yr[2025], R2026=yr[2026], n2024=ny[2024], n2025=ny[2025], n2026=ny[2026]))
                if not comp: port[name] = f
        w1 = weekly(port['S1'], t0, nw); w2 = weekly(port['S1+Q2'], t0, nw); wd = w2 - w1
        bd = block_boot(wd); b2 = block_boot(w2); b1 = block_boot(w1)
        boots.append(dict(scen=sc, S1_sumR=w1.sum(), S1Q2_sumR=w2.sum(), diff=wd.sum(), diff_lo=np.quantile(bd, .05), diff_hi=np.quantile(bd, .95), p_diff_le0=(bd <= 0).mean(),
                          S1_lo=np.quantile(b1, .05), S1_hi=np.quantile(b1, .95), S1Q2_lo=np.quantile(b2, .05), S1Q2_hi=np.quantile(b2, .95)))
    pd.DataFrame(rows).to_csv(f'{paths.RES}/portfolio_sets.csv', index=False)
    pd.DataFrame(boots).to_csv(f'{paths.RES}/bootstrap_S1Q2_vs_S1.csv', index=False)
    df = pd.DataFrame(rows)
    print(df[~df.compounding].pivot(index='set', columns='scen', values='sumR').round(0).reindex(list(SETS)).to_string())
    print(); print('maxDD % (фіксований депозит):'); print(df[~df.compounding].pivot(index='set', columns='scen', values='maxDD').round(0).reindex(list(SETS)).to_string())
    print(); print('2026 ΣR (фіксований депозит):'); print(df[~df.compounding].pivot(index='set', columns='scen', values='R2026').round(0).reindex(list(SETS)).to_string())
    print(); print(pd.DataFrame(boots).round(2).to_string())
