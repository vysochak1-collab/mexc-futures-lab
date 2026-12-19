"""S1 і S1+Q2* при ринковому вході (market_normal / market_stress): результат по роках і місяцях, база ризику 1.0% та 2.5%, фіксований депозит і compounding."""
import numpy as np, pandas as pd
import paths
import combo_run as C, combo2_run as C2
A = C.A
C2.build()
A.ASYM['Q1_SHORT_BO'] = 1.0; A.ASYM['Q2_LONG_TOP10'] = 0.85; A.OUT = C.ALL
START = 1000.0
END_MS = pd.Timestamp('2026-12-19', tz='UTC').value // 10**6

def eq_at(ts, eq, t):
    i = np.searchsorted(ts, t, side='right') - 1
    return START if i < 0 else eq[i]

def report(curve, comp):
    ts = np.array([c[0] for c in curve], float); eq = np.array([c[1] for c in curve], float)
    yrs = {}
    for y in (2024, 2025, 2026):
        t0 = pd.Timestamp(f'{y}-01-01', tz='UTC').value // 10**6; t1 = pd.Timestamp(f'{y+1}-01-01', tz='UTC').value // 10**6
        e0 = eq_at(ts, eq, t0); e1 = eq_at(ts, eq, t1)
        yrs[y] = (e1 - e0) / (e0 if comp else START) * 100
    mr = []
    for m in pd.period_range('2024-01', '2026-12', freq='M'):
        t0 = m.start_time.tz_localize('UTC').value // 10**6; t1 = (m + 1).start_time.tz_localize('UTC').value // 10**6
        e0 = eq_at(ts, eq, t0); e1 = eq_at(ts, eq, t1)
        mr.append((e1 - e0) / (e0 if comp else START) * 100)
    mr = np.array(mr)
    peak = START; tpeak = ts[0]; longest = 0.0
    for t, e in zip(ts, eq):
        if e > peak:
            longest = max(longest, (t - tpeak) / 86.4e6); peak = e; tpeak = t
    longest = max(longest, (END_MS - tpeak) / 86.4e6)          # включно з незавершеним періодом під попереднім піком
    return yrs, mr, longest

rows = []
for sc in ('market_normal', 'market_stress'):
    d = A.load(sc)
    for base in (1.0, 2.5):
        for name, eng in {'S1': ['S1_SHORT'], 'S1+Q2': ['S1_SHORT', 'Q2_LONG_TOP10']}.items():
            for comp in (False, True):
                f, curve, eq = A.portfolio(d, comp, engines=eng, base_risk=base)
                s = A.portfolio_summary(f, curve, eq)
                yrs, mr, uw = report(curve, comp)
                rows.append(dict(scen=sc, base=base, set=name, comp=comp, n=s['n'], trades_per_month=s['n'] / 35.0, wr=s['wr'], avgR=s['avgR'], sumR=s['sumR'], end=s['end'], ret=s['ret'], maxDD=s['mdd'],
                                 y2024=yrs[2024], y2025=yrs[2025], y2026=yrs[2026], month_worst=mr.min(), month_best=mr.max(), months_positive_pct=(mr > 0).mean() * 100, underwater_days=uw))
df = pd.DataFrame(rows); df.to_csv(f'{paths.RES}/market_entry_report.csv', index=False)
for comp in (False, True):
    print('=' * 30, 'compounding' if comp else 'фіксований депозит $1000 (прибуток не реінвестується; % — від $1000 / від капіталу на початок року при compounding)')
    for sc in ('market_normal', 'market_stress'):
        for base in (1.0, 2.5):
            print(f'-- {sc}, база ризику {base}%')
            for name in ('S1', 'S1+Q2'):
                r = df[(df.scen == sc) & (df.base == base) & (df.set == name) & (df.comp == comp)].iloc[0]
                print(f'   {name:6s} угод {int(r.n):4d} (≈{r.trades_per_month:.0f}/міс) WR {r.wr:.0f}% avgR {r.avgR:+.3f} ΣR {r.sumR:+.0f} | $1000→${r.end:,.0f} ({r.ret:+.0f}%) maxDD {r.maxDD:.1f}% | по роках 2024 {r.y2024:+.0f}% 2025 {r.y2025:+.0f}% 2026 {r.y2026:+.0f}% | '
                      f'місяць: гірший {r.month_worst:+.1f}%, кращий {r.month_best:+.1f}%, додатних {r.months_positive_pct:.0f}% | найдовше під попереднім піком {r.underwater_days:.0f} діб')
