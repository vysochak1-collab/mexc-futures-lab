"""Чутливість S1+Q2* до базового ризику на угоду (у застосунку 2.5% × коефіцієнт двигуна)."""
import numpy as np, pandas as pd
import paths
import combo_run as C
A = C.A
A.ASYM['Q1_SHORT_BO'] = 1.0; A.ASYM['Q2_LONG_TOP10'] = 0.85; A.OUT = C.ALL
rows = []
for sc in C.SC5:
    d = A.load(sc)
    for b in (0.5, 1.0, 1.5, 2.5):
        for name, eng in {'S1': ['S1_SHORT'], 'S1+Q2': ['S1_SHORT', 'Q2_LONG_TOP10']}.items():
            for comp in (False, True):
                f, curve, eq = A.portfolio(d, comp, engines=eng, base_risk=b)
                s = A.portfolio_summary(f, curve, eq)
                rows.append(dict(scen=sc, base=b, set=name, comp=comp, end=s['end'], ret=s['ret'], maxDD=s['mdd']))
df = pd.DataFrame(rows); df.to_csv(f'{paths.RES}/risk_sensitivity.csv', index=False)
for comp in (False, True):
    print('--- compounding =', comp, ' (кінцевий капітал з $1000 / maxDD %)')
    for name in ('S1', 'S1+Q2'):
        x = df[(df['set'] == name) & (df.comp == comp)]
        t = x.assign(v=x.apply(lambda r: f"${r.end:,.0f}/{r.maxDD:.0f}%", axis=1)).pivot(index='base', columns='scen', values='v')
        print(name); print(t[C.SC5].to_string())
