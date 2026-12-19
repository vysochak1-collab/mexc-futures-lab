"""Портфель за правилами застосунку v28.1: S1 (реальний двигун) окремо та разом із Q1* (+ опційно FLAG), 5 сценаріїв."""
import sys, os, json, shutil
import paths
import numpy as np, pandas as pd
sys.argv = ['x', f'{paths.WORK}/out_all', paths.DATA, paths.RES]
sys.path.insert(0, paths.TOOLS)
import analyze_v281 as A

ALL = f'{paths.WORK}/out_all'
os.makedirs(ALL, exist_ok=True)
SC5 = ['app_optimistic', 'realistic', 'tiered_stress', 'market_normal', 'market_stress']

def build_all(q1dir=None, tag='Q1_SHORT_BO'):
    q1dir = q1dir or f'{paths.WORK}/out_q1'
    for sc in SC5:
        k = pd.read_csv(f'{paths.S1TRADES}/trades_{sc}.csv')
        q = pd.read_csv(f'{q1dir}/trades_{sc}.csv')
        pd.concat([k, q], ignore_index=True).sort_values('sigTime', kind='stable').to_csv(f'{ALL}/trades_{sc}.csv', index=False)

def run_portfolios(engine_sets, comp_opts=(False, True), asym_q1=1.0, **kw):
    A.ASYM['Q1_SHORT_BO'] = asym_q1
    A.OUT = ALL
    res = {}
    for sc in SC5:
        d = A.load(sc)
        for name, eng in engine_sets.items():
            for comp in comp_opts:
                f, curve, eq = A.portfolio(d, comp, engines=eng, **kw)
                s = A.portfolio_summary(f, curve, eq)
                yr = {}
                for y in (2024, 2025, 2026):
                    r = [a['R'] for a in f if a['year'] == y]; yr[y] = (len(r), float(np.sum(r)))
                res[(sc, name, comp)] = (s, yr)
    return res

if __name__ == '__main__':
    build_all()
    sets = {'S1': ['S1_SHORT'], 'Q1': ['Q1_SHORT_BO'], 'S1+Q1': ['S1_SHORT', 'Q1_SHORT_BO'], 'S1+Q1+FLAG': ['S1_SHORT', 'Q1_SHORT_BO', 'FLAG_CONT_4H'],
            'v28.1 повний (S1+FLAG+B2)': ['S1_SHORT', 'FLAG_CONT_4H', 'B2_FLUSH_TOP60']}
    res = run_portfolios(sets)
    for comp in (False, True):
        print('=' * 40, 'compounding =', comp)
        for sc in SC5:
            print('--', sc)
            for name in sets:
                s, yr = res[(sc, name, comp)]
                print(f'   {name:26s} угод={s["n"]:4d} avgR={s["avgR"]:+.3f} ΣR={s["sumR"]:+7.1f} $1000→${s["end"]:>7,.0f} maxDD={s["mdd"]:4.1f}% | по роках ΣR: ' +
                      ' '.join(f'{y}:{v[1]:+.0f}({v[0]})' for y, v in yr.items()))
