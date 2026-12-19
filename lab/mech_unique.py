"""Лімітний (як у застосунку) чи ринковий вхід для S1: порівняння на УНІКАЛЬНИХ сетапах (перший сигнал на монету в межах 4H-вікна), обіг ≥ $2M."""
import numpy as np, pandas as pd
import combo_run as C, combo2_run as C2
A = C.A
C2.build()
A.ASYM['Q1_SHORT_BO'] = 1.0; A.ASYM['Q2_LONG_TOP10'] = 0.85; A.OUT = C.ALL
dl = A.load('realistic'); dm = A.load('market_normal'); ds = A.load('market_stress')

def prep(d):
    u = d[(d.turn24 >= 2e6) & (d.engine == 'S1_SHORT')].copy()
    u['w4'] = ((u.sigTime - 60_000 - 3_600_000) // 1000 // (4 * 3600)).astype(int)   # номер 4H-вікна, у якому виникла перевірка
    return u.sort_values('sigTime').drop_duplicates(['sym', 'w4'], keep='first')

ul = prep(dl)
m = ul.merge(dm[['sym', 'sigTime', 'Rnet']].rename(columns={'Rnet': 'R_mkt'}), on=['sym', 'sigTime']) \
      .merge(ds[['sym', 'sigTime', 'Rnet']].rename(columns={'Rnet': 'R_stress'}), on=['sym', 'sigTime'])
f = m[m.filled]; u = m[~m.filled]
print('S1: перший сигнал на монету за 4H-вікно, обіг ≥ $2M: n=%d; лімітом заповнено %d (%.0f%%)' % (len(m), len(f), len(f) / len(m) * 100))
print('  ринковий вхід (market_normal): заповнені лімітом avgR=%+.3f | не заповнені avgR=%+.3f | усі разом=%+.3f' % (f.R_mkt.mean(), u.R_mkt.mean(), m.R_mkt.mean()))
print('  ринковий вхід (market_stress): заповнені лімітом avgR=%+.3f | не заповнені avgR=%+.3f | усі разом=%+.3f' % (f.R_stress.mean(), u.R_stress.mean(), m.R_stress.mean()))
print('  лімітний вхід (realistic): avgR серед заповнених = %+.3f (n=%d); у розрахунку на ВСІ сигнали (незаповнені = 0): %+.3f' % (f.Rnet.mean(), len(f), f.Rnet.sum() / len(m)))
for y, g in m.groupby('year'):
    gf = g[g.filled]; gu = g[~g.filled]
    print(f'    {y}: n={len(g):5d} | ринок усі {g.R_mkt.mean():+.3f} | заповнені {gf.R_mkt.mean():+.3f} (n={len(gf)}) | незаповнені {gu.R_mkt.mean():+.3f} (n={len(gu)}) | ліміт на всі сигнали {gf.Rnet.sum()/len(g):+.3f}')
