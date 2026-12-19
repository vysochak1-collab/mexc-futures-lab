"""(1) Механізм переваги ринкового входу над лімітним для S1; (2) кумулятивний R по кварталах для S1, S1+Q2, S1+Q1."""
import numpy as np, pandas as pd, json
import paths
import combo_run as C, combo2_run as C2
A = C.A
C2.build()
A.ASYM['Q1_SHORT_BO'] = 1.0; A.ASYM['Q2_LONG_TOP10'] = 0.85; A.OUT = C.ALL
# (1) ті самі сигнали S1: лімітне заповнення (realistic) vs ринковий вхід (market_normal)
dl = A.load('realistic'); dm = A.load('market_normal')
def ded(d):
    u = d[(d.turn24 >= 2e6) & (d.engine == 'S1_SHORT')]
    return A.dedupe(u)
ul = dl[(dl.turn24 >= 2e6) & (dl.engine == 'S1_SHORT')]
m = ul.merge(dm[['sym', 'sigTime', 'Rnet']].rename(columns={'Rnet': 'R_mkt'}), on=['sym', 'sigTime'])
fil = m[m.filled]; unf = m[~m.filled]
print('S1 сигналів (обіг ≥ $2M, без cooldown):', len(m), '| лімітом заповнено', len(fil), f'({len(fil)/len(m)*100:.0f}%)')
print('  за ринковим входом: заповнені лімітом avgR=%+.3f (n=%d) | НЕ заповнені лімітом avgR=%+.3f (n=%d)' % (fil.R_mkt.mean(), len(fil), unf.R_mkt.mean(), len(unf)))
print('  заповнені лімітом: avgR при лімітному вході (з фандингом) = %+.3f' % fil.Rnet.mean())
for y, g in m.groupby('year'):
    f_ = g[g.filled]; u_ = g[~g.filled]
    print(f'    {y}: заповнені (ринок) {f_.R_mkt.mean():+.3f} (n={len(f_)}) | незаповнені (ринок) {u_.R_mkt.mean():+.3f} (n={len(u_)})')
# (2) кумулятивний R по кварталах (фіксований депозит; правила застосунку)
out = {}
for sc in ('realistic', 'market_normal'):
    d = A.load(sc)
    for name, eng in {'S1': ['S1_SHORT'], 'S1+Q2': ['S1_SHORT', 'Q2_LONG_TOP10'], 'S1+Q1': ['S1_SHORT', 'Q1_SHORT_BO'], 'Q2': ['Q2_LONG_TOP10']}.items():
        f, curve, eq = A.portfolio(d, False, engines=eng)
        s = pd.Series([a['R'] for a in f], index=pd.to_datetime([a['exitT'] for a in f], unit='ms', utc=True)).sort_index()
        q = s.resample('QE').sum().cumsum()
        out[(sc, name)] = q
tbl = pd.DataFrame({f'{k[0]}|{k[1]}': v for k, v in out.items()})
tbl.index = [f'{i.year}Q{(i.month - 1)//3 + 1}' for i in tbl.index]
tbl.round(1).to_csv(f'{paths.RES}/cumR_by_quarter.csv')
print(tbl.round(0).to_string())
