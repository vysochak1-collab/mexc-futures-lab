"""Портфель за правилами застосунку з довгим рукавом Q2* та/або Q1*."""
import sys, os
import paths
import numpy as np, pandas as pd
import combo_run as C
A = C.A
SC5 = C.SC5
def build(q1=f'{paths.WORK}/out_q1', q2=f'{paths.WORK}/out_q2'):
    for sc in SC5:
        k = pd.read_csv(f'{paths.S1TRADES}/trades_{sc}.csv')
        a = pd.read_csv(f'{q1}/trades_{sc}.csv'); b = pd.read_csv(f'{q2}/trades_{sc}.csv')
        pd.concat([k, a, b], ignore_index=True).sort_values('sigTime', kind='stable').to_csv(f'{C.ALL}/trades_{sc}.csv', index=False)
def go(sets, label, comp_opts=(False,), asym=None, **kw):
    A.ASYM['Q1_SHORT_BO'] = 1.0; A.ASYM['Q2_LONG_TOP10'] = 0.85
    if asym: A.ASYM.update(asym)
    A.OUT = C.ALL
    out = {}
    print('#' * 20, label)
    for sc in SC5:
        d = A.load(sc)
        print('--', sc)
        for name, eng in sets.items():
            for comp in comp_opts:
                f, curve, eq = A.portfolio(d, comp, engines=eng, **kw)
                s = A.portfolio_summary(f, curve, eq)
                yr = {y: (sum(1 for a in f if a['year'] == y), sum(a['R'] for a in f if a['year'] == y)) for y in (2024, 2025, 2026)}
                out[(sc, name, comp)] = (s, yr)
                print(f'   {name:22s} comp={int(comp)} угод={s["n"]:4d} avgR={s["avgR"]:+.3f} ΣR={s["sumR"]:+7.1f} $1000→${s["end"]:>7,.0f} maxDD={s["mdd"]:4.1f}% | ΣR по роках: ' + ' '.join(f'{y}:{v[1]:+.0f}({v[0]})' for y, v in yr.items()))
    return out
if __name__ == '__main__':
    build()
    sets = {'S1': ['S1_SHORT'], 'Q2': ['Q2_LONG_TOP10'], 'S1+Q2': ['S1_SHORT', 'Q2_LONG_TOP10'], 'S1+Q1+Q2': ['S1_SHORT', 'Q1_SHORT_BO', 'Q2_LONG_TOP10'],
            'S1+Q1': ['S1_SHORT', 'Q1_SHORT_BO']}
    go(sets, 'слоти 4 / 2 на двигун / 6 на добу (як у застосунку)')
    go(sets, 'слоти 6 / 3 на двигун / 8 на добу', slots=6, per_eng=3, daily_target=8)
