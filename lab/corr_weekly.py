"""Чи диверсифікує Q2* (і Q1*) відносно S1? Кореляція тижневих сум R (угоди кожного двигуна окремо, cooldown застосунку, обіг ≥ $2M, без обмеження слотів)."""
import numpy as np, pandas as pd
import combo_run as C, combo2_run as C2
A = C.A
C2.build()
A.ASYM['Q1_SHORT_BO'] = 1.0; A.ASYM['Q2_LONG_TOP10'] = 0.85; A.OUT = C.ALL
ENG = {'S1': 'S1_SHORT', 'Q1*': 'Q1_SHORT_BO', 'Q2*': 'Q2_LONG_TOP10'}
for sc in ('realistic', 'market_normal'):
    d = A.load(sc)
    d = d[d.turn24 >= 2e6]
    wk = {}
    for nm, e in ENG.items():
        x = A.dedupe(d[d.engine == e])
        x = x[x.filled]
        w = pd.to_datetime(x.fillTime, unit='ms', utc=True).dt.tz_localize(None).dt.to_period('W').dt.start_time
        wk[nm] = x.groupby(w).Rnet.sum()
    T = pd.DataFrame(wk).fillna(0.0)
    T = T[(T.index >= '2024-01-01') & (T.index < '2026-12-14')]
    print(f'--- {sc}: тижнів {len(T)}; середній тижневий ΣR: ' + ', '.join(f'{k} {T[k].mean():+.2f}' for k in T.columns))
    for a, b in (('S1', 'Q1*'), ('S1', 'Q2*'), ('Q1*', 'Q2*')):
        pe = T[a].corr(T[b]); sp = T[a].corr(T[b], method='spearman')
        by = '; '.join(f'{y}: {T[a][T.index.year == y].corr(T[b][T.index.year == y]):+.2f}' for y in (2024, 2025, 2026))
        print(f'    {a} ~ {b}: Пірсон {pe:+.2f}, Спірмен {sp:+.2f} | по роках (Пірсон) {by}')
