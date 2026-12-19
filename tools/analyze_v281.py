# Аналіз результатів replay v28.1 на 3-річних даних. Запуск: python3 analyze_v281.py <out_dir> <data_dir> <result_dir>
# Скрипти лабораторії задають sys.argv = [x, out_dir, data_dir, result_dir] перед імпортом цього модуля.
import sys, math, json, os
import numpy as np, pandas as pd
from collections import defaultdict

OUT, DATA, RES = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(RES, exist_ok=True)
H = 3_600_000
ASYM = {'S1_SHORT': 1.15, 'FLAG_CONT_4H': 0.85, 'B2_FLUSH_TOP60': 0.85}
SCEN = ['app_optimistic', 'realistic', 'tiered_stress']
MIN_TURN = 2_000_000.0

# ---------------------------------------------------------------- фандинг
FUND = None   # 'LINKUSDT' -> (t_ms[], cum[]); читається з parquet при першому виклику cumf (тести без даних імпортують модуль без читання файлів)

def _load_funding():
    fm = pd.read_parquet(f'{DATA}/funding_mexc.parquet'); fb = pd.read_parquet(f'{DATA}/funding_binance.parquet')
    fm['symbol'] = fm['symbol'].astype(str); fb['symbol'] = fb['symbol'].astype(str)
    out = {}
    fmg = {k: g.sort_values('t') for k, g in fm.groupby('symbol')}; fbg = {k: g.sort_values('t') for k, g in fb.groupby('symbol')}
    for sym in set(fmg) | set(fbg):
        ts = []; rs = []
        m = fmg.get(sym); b = fbg.get(sym)
        if m is not None and len(m):
            first = int(m['t'].iloc[0])
            if b is not None and len(b):
                b2 = b[b['t'] < first]; ts.append(b2['t'].to_numpy(np.int64)); rs.append(b2['rate'].to_numpy(np.float64))
            ts.append(m['t'].to_numpy(np.int64)); rs.append(m['rate'].to_numpy(np.float64))
        elif b is not None and len(b):
            ts.append(b['t'].to_numpy(np.int64)); rs.append(b['rate'].to_numpy(np.float64))
        if not ts: continue
        t = np.concatenate(ts) * 1000; r = np.concatenate(rs); o = np.argsort(t, kind='stable')
        out[sym.replace('_', '')] = (t[o], np.concatenate([[0.0], np.cumsum(r[o])]))
    return out

def cumf(sym, x_ms):
    global FUND
    if FUND is None: FUND = _load_funding()
    f = FUND.get(sym)
    if f is None: return np.zeros(len(x_ms))
    return f[1][np.searchsorted(f[0], x_ms, side='right')]

def load(sc):
    d = pd.read_csv(f'{OUT}/trades_{sc}.csv')
    d['filled'] = d['filled'].astype(bool); d['pyr'] = d['pyr'].astype(bool)
    d['year'] = pd.to_datetime(d.sigTime, unit='ms', utc=True).dt.year
    d['slFrac'] = np.maximum(d['slPct'], 0.005)
    # фандинг у R: лонг платить ставку, шорт отримує; піраміда збільшує позицію у 1.5 раза після спрацювання
    d['fundR'] = 0.0
    f = d['filled'].to_numpy()
    for sym, g in d[f].groupby('sym'):
        idx = g.index.to_numpy()
        c_ex = cumf(sym, g['exitTime'].to_numpy()); c_fi = cumf(sym, g['fillTime'].to_numpy())
        tot = c_ex - c_fi
        pyr = g['pyr'].to_numpy(); pt = g['pyrTime'].to_numpy()
        c_py = np.where(pyr, cumf(sym, np.where(pyr, pt, g['fillTime'].to_numpy())), c_ex)
        tot = tot + np.where(pyr, 0.5 * (c_ex - c_py), 0.0)
        sign = np.where(g['dir'].to_numpy() == 'LONG', -1.0, 1.0)
        d.loc[idx, 'fundR'] = sign * tot / g['slFrac'].to_numpy()
    d['Rnet'] = d['R'] + d['fundR']
    return d

def stats(df, col='R'):
    f = df[df.filled]
    if len(f) == 0: return None
    R = f[col].to_numpy(); w = R[R > 0]; l = R[R <= 0]
    pf = w.sum() / -l.sum() if l.sum() < 0 else float('inf')
    return dict(sig=len(df), fill=len(f) / len(df) * 100, n=len(f), wr=(R > 0).mean() * 100, avgR=R.mean(), se=R.std(ddof=0) / math.sqrt(len(R)),
                pf=pf, sumR=R.sum(), avgWin=w.mean() if len(w) else 0.0, avgLoss=l.mean() if len(l) else 0.0, medHold=float(np.median(f['holdH'])))

def dedupe(df):
    """Правило hasRecentSignal застосунку без обмеження слотів: символ заблокований, поки угода відкрита,
    потім 8 год (12 год для B2) після виходу; непрофінансований сигнал блокує символ на 90 хв."""
    keep = np.zeros(len(df), bool); df = df.sort_values('sigTime'); pos = {i: k for k, i in enumerate(df.index)}
    until = {}
    for i, r in zip(df.index, df.itertuples(index=False)):
        if r.sigTime < until.get(r.sym, 0): continue
        keep[pos[i]] = True
        cd = 12 * H if r.engine == 'B2_FLUSH_TOP60' else 8 * H
        until[r.sym] = (r.exitTime + cd) if r.filled else (r.sigTime + 90 * 60_000)
    return df[keep]

def fmt(s):
    return ('n=%4d fill=%5.1f%% WR=%5.1f%% avgR=%+.3f±%.3f PF=%.2f sumR=%+8.1f avgWin=%+.2f avgLoss=%+.2f holdMed=%4.0fч' %
            (s['n'], s['fill'], s['wr'], s['avgR'], s['se'], s['pf'], s['sumR'], s['avgWin'], s['avgLoss'], s['medHold'])) if s else '—'

# ---------------------------------------------------------------- RiskManager (порт 1:1 з RiskManager.kt)
def risk_usdt(dep, slfrac, strat, brake, guard, base=2.5, maxlev=20, mm_pct=30.0, mk=0.0, tk=0.0002):
    asym = ASYM[strat]
    base = min(max(base, 0.25), 5.0)
    sl = min(max(slfrac, 0.005), 0.35)
    tgt = min(max(base * asym * brake * guard, 0.25), 4.5)
    tot = max(sl + mk + tk, 0.008)
    risk = dep * tgt / 100.0
    liq = max(1, math.floor(0.62 / (sl + 0.004)))
    levcap = min(min(max(maxlev, 1), 50), liq); levcap = max(1, min(50, levcap))
    lev = min(levcap, max(4, min(10, levcap)))
    notional = risk / tot; margin = notional / lev; mx = dep * min(max(mm_pct / 100.0, 0.05), 0.5)
    if margin > mx and lev < levcap:
        lev = min(max(math.ceil(notional / mx), lev), levcap); margin = notional / lev
    if margin > mx:
        margin = mx; notional = margin * lev; risk = notional * tot
    return risk

# ---------------------------------------------------------------- портфель за правилами застосунку
def portfolio(d, compounding, sleep_guard=True, engines=None, brake_on=True, guard_on=True, slots=4, per_eng=2, daily_target=6,
              be_unlock=True, dcap=True, col='Rnet', start=1000.0, min_turn=MIN_TURN, base_risk=2.5):
    c = d[(d['turn24'] >= min_turn)].copy()
    if engines: c = c[c.engine.isin(engines)]
    kyiv = pd.to_datetime(c['sigTime'], unit='ms', utc=True).dt.tz_convert('Europe/Kyiv').dt.hour.to_numpy()
    c['kh'] = kyiv
    by_t = defaultdict(list)
    for r in c.itertuples(index=False): by_t[r.sigTime].append(r)
    equity = start; hwm = start; cumR = 0.0; peakR = 0.0
    consec = defaultdict(int)
    active = []            # записи: dict(pending/open)
    closed_recent = []     # (exitT, R, usd)
    until = {}             # sym -> заблоковано до
    hist = []              # (exitT, usd, R, eng, year...)
    admitted = []
    curve = []
    def settle(T):
        nonlocal equity, hwm, cumR, peakR, active
        done = [a for a in active if (a['filled'] and a['exitT'] <= T) or ((not a['filled']) and a['T'] + 60 * 60_000 <= T)]
        if not done: return
        done.sort(key=lambda a: a['exitT'] if a['filled'] else a['T'] + 60 * 60_000)
        for a in done:
            active.remove(a)
            if not a['filled']:
                until[a['sym']] = a['T'] + 90 * 60_000; continue
            usd = a['R'] * a['risk']
            equity += usd; hwm = max(hwm, equity); cumR += a['R']; peakR = max(peakR, cumR)
            cd = 12 * H if a['eng'] == 'B2_FLUSH_TOP60' else 8 * H
            until[a['sym']] = a['exitT'] + cd
            if a['R'] > 0: consec[a['eng']] = 0
            elif a['R'] <= -0.25: consec[a['eng']] += 1
            closed_recent.append((a['exitT'], a['R'], usd))
            curve.append((a['exitT'], equity))
            hist.append(a)
    for T in sorted(by_t):
        settle(T)
        if sleep_guard:
            kh = by_t[T][0].kh
            if 0 <= kh <= 7: continue
        dep = equity if compounding else start
        cutoff = T - 24 * H
        recent = [x for x in closed_recent if x[0] >= cutoff]
        sumR = sum(x[1] for x in recent); sumU = sum(x[2] for x in recent)
        if dcap and (sumR <= -4.0 or (sumU < 0 and -sumU / max(dep, 10) * 100 >= 10.0)): continue
        cands = sorted(by_t[T], key=lambda r: -r.rank)
        sym_open = {a['sym'] for a in active}
        def inbe(a): return be_unlock and a['filled_known'] and a['beT'] > 0 and a['beT'] <= T
        openTotal = len(active); openRisk = sum(1 for a in active if not inbe(a))
        dailyUsed = sum(1 for a in admitted if a['T'] >= cutoff and a['filled'] and a['fillT'] <= T)
        hard = slots + (3 if be_unlock else 0)
        for r in cands:
            if r.sym in sym_open: continue
            if until.get(r.sym, 0) > T: continue
            if openTotal >= hard or openRisk >= slots: break
            if dailyUsed >= daily_target: break
            engRisk = sum(1 for a in active if a['eng'] == r.engine and not inbe(a))
            if engRisk >= per_eng: continue
            brake = 1.0
            if brake_on:
                eqdd = (max(hwm, dep) - equity) / max(hwm, dep) * 100 if compounding else (max(hwm, start) - equity) / max(hwm, start) * 100
                eff = max(eqdd, abs(cumR - peakR) * base_risk * 0.85)   # як getDdBrakeStatus: |просадка в R| × maxRiskPct × 0.85
                brake = 0.5 if eff >= 25 else (0.75 if eff >= 15 else 1.0)
            guard = 0.5 if (guard_on and consec[r.engine] >= 3) else 1.0
            ru = risk_usdt(max(dep, 10.0), r.slPct, r.engine, brake, guard, base=base_risk)
            a = dict(sym=r.sym, eng=r.engine, T=T, filled=bool(r.filled), filled_known=False, fillT=r.fillTime, exitT=r.exitTime, beT=r.beTime,
                     R=getattr(r, col if col != 'Rnet' else 'Rnet'), risk=ru, year=r.year)
            a['filled_known'] = True
            active.append(a); admitted.append(a); sym_open.add(r.sym); openTotal += 1; openRisk += 1
            if r.filled: dailyUsed += 1
    settle(10 ** 15)
    f = [a for a in hist]
    return f, curve, equity

def maxdd(curve, start):
    peak = start; mdd = 0.0
    for _, e in curve:
        peak = max(peak, e); mdd = max(mdd, (peak - e) / peak * 100 if peak > 0 else 0)
    return mdd

def portfolio_summary(f, curve, eq, start=1000.0):
    if not f: return None
    R = np.array([a['R'] for a in f]); w = R[R > 0]; l = R[R <= 0]
    return dict(n=len(f), wr=(R > 0).mean() * 100, avgR=R.mean(), pf=(w.sum() / -l.sum() if l.sum() < 0 else float('inf')), sumR=R.sum(), end=eq, ret=(eq / start - 1) * 100, mdd=maxdd(curve, start))

if __name__ == '__main__':
    res = {}
    for sc in SCEN:
        d = load(sc); d.to_csv(f'{RES}/trades_with_funding_{sc}.csv', index=False)
        print('=' * 110); print('СЦЕНАРІЙ', sc, '| сирих сигналів', len(d), '| відфільтровано обігом <$2M:', int((d.turn24 < MIN_TURN).sum()))
        u = d[d.turn24 >= MIN_TURN]
        ded = dedupe(u)
        print('-- на сигнал після cooldown (без обмеження слотів), обіг ≥ $2M: сигналів', len(ded))
        rows = {}
        for e in ['S1_SHORT', 'FLAG_CONT_4H', 'B2_FLUSH_TOP60', 'ALL']:
            sub = ded if e == 'ALL' else ded[ded.engine == e]
            s0 = stats(sub, 'R'); s1 = stats(sub, 'Rnet')
            print(f'   {e:15s} без фандингу: {fmt(s0)}'); print(f'   {"":15s} з фандингом : avgR={s1["avgR"]:+.3f} PF={s1["pf"]:.2f} sumR={s1["sumR"]:+.1f}' if s1 else '')
            rows[e] = (s0, s1)
        print('   по роках (ALL, з фандингом):')
        for y, g in ded.groupby('year'):
            s = stats(g, 'Rnet'); print(f'     {y}: n={s["n"]:4d} WR={s["wr"]:.1f}% avgR={s["avgR"]:+.3f}±{s["se"]:.3f} PF={s["pf"]:.2f} sumR={s["sumR"]:+.1f}')
        print('   по роках та двигунах (avgR з фандингом, n):')
        for e in ['S1_SHORT', 'FLAG_CONT_4H', 'B2_FLUSH_TOP60']:
            parts = []
            for y, g in ded[ded.engine == e].groupby('year'):
                s = stats(g, 'Rnet'); parts.append(f'{y}: {s["avgR"]:+.2f} (n={s["n"]})' if s else f'{y}: —')
            print(f'     {e:15s} ' + ' | '.join(parts))
        for comp in (False, True):
            f, curve, eq = portfolio(d, comp)
            s = portfolio_summary(f, curve, eq)
            print(f'-- ПОРТФЕЛЬ за правилами застосунку (4 слоти, 2/двигун, 6/добу, БУ-розблокування, DD-гальмо, 3-SL, ліміт дня, сон-гард Київ 00–07), compounding={comp}:')
            print(f'     угод={s["n"]} WR={s["wr"]:.1f}% avgR={s["avgR"]:+.3f} PF={s["pf"]:.2f} sumR={s["sumR"]:+.1f}  $1000 → ${s["end"]:,.0f} ({s["ret"]:+.0f}%)  maxDD={s["mdd"]:.1f}%')
            res[f'{sc}_comp{comp}'] = s
    json.dump(res, open(f'{RES}/portfolio_summary.json', 'w'), indent=1, default=float)
