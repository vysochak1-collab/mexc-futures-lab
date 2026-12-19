"""Контроль: старий симулятор лабораторії (lab4/sim.so: вхід за open наступної 1H, стоп від open, трейл 2.6×ATR Wilder від закриття бару входу)
на НОВИХ даних. Відділяє ефект даних від ефекту моделі виконання реплею."""
import ctypes, collections, sys
import paths
import numpy as np, pandas as pd
import data5 as D, q1lib as Q
lib = ctypes.CDLL(paths.build_lib('simold')); _p = np.ctypeslib.ndpointer
lib.sim_events.argtypes = [ctypes.c_int, _p(np.int64), _p(np.int64), _p(np.int32), _p(np.float64), _p(np.float64), _p(np.int32), _p(np.float64), _p(np.float64),
                           _p(np.float64), _p(np.float64), _p(np.float64), _p(np.float64), _p(np.float64),
                           ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double,
                           _p(np.int64), _p(np.float64), _p(np.int32)]
def old_sim(sig, slip=0.0005, tk=0.0002, H=240, trail=2.6):
    n = len(sig['qs']); q0 = np.asarray(sig['qs'], np.int64) + 1; sid = np.asarray(sig['sid'])
    gend = (D.OFF[sid + 1] - 1).astype(np.int64)
    oj = np.zeros(n, np.int64); oR = np.zeros(n); ok = np.zeros(n, np.int32)
    lib.sim_events(n, np.ascontiguousarray(q0), gend, np.asarray(sig['d'], np.int32), np.asarray(sig['dist'], np.float64), np.zeros(n), np.full(n, H, np.int32),
                   np.full(n, trail), np.zeros(n), D.GO, D.GH, D.GL, D.GC, D.GA, slip, slip, tk, 0.0, 0, 0.0003, oj, oR, ok)
    return pd.DataFrame(dict(sid=sid, q0=q0, j=oj, R=oR, kind=ok, t=D.GT[q0], rank=sig['rank']))
def nonoverlap(df):
    out = []
    for s, g in df.sort_values(['sid', 'q0']).groupby('sid'):
        last = -1
        for r in g.itertuples():
            if r.q0 > last: out.append(r.Index); last = r.j
    return df.loc[out]
def yr(t): return pd.to_datetime(t, unit='s', utc=True).year
def rep(name, sig, **kw):
    df = nonoverlap(old_sim(sig, **kw)); df['y'] = yr(df.t.to_numpy())
    g = df.groupby('y').R.agg(['count', 'mean', 'sum'])
    print(f'{name:38s} n={len(df):4d} avgR={df.R.mean():+.3f} ΣR={df.R.sum():+6.0f} | ' + ' | '.join(f'{int(y)}: n={int(r["count"])} {r["mean"]:+.3f}' for y, r in g.iterrows()))
    return df
if __name__ == '__main__':
    sig = Q.gen_breakout(N=30, vzmin=1.5, d=-1, gate='btc', incl_maj=False)
    rep('Q1* старий симулятор (slip .05%, taker)', sig)
    rep('Q1* старий симулятор, slip 0.10%', sig, slip=0.0010)
    sig_all = Q.gen_breakout(N=30, vzmin=1.5, d=-1, gate='btc', incl_maj=True)
    rep('Q1* на всіх монетах (incl. мажори)', sig_all)
    sig_nog = Q.gen_breakout(N=30, vzmin=1.5, d=-1, gate='none', incl_maj=False)
    rep('Q1* без BTC-фільтра', sig_nog)
