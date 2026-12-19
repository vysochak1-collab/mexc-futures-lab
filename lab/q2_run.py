import sys, os
import paths
import numpy as np, pandas as pd
sys.argv = ['x', f'{paths.WORK}/out_q2', paths.DATA, paths.RES]
sys.path.insert(0, paths.TOOLS)
import analyze_v281 as A
import data5 as D, q1lib as Q, topk5 as TK
from q1_run import per_year

def gen_q2(K=10, N=42, vzmin=1.0):
    return Q.gen_breakout(N=N, vzmin=vzmin, d=+1, gate='btc', incl_maj=True, sids=range(len(D.SYMS)),
                          extra=lambda sid, ks, qg, q0g: TK.in_topk(sid, q0g, K))

if __name__ == '__main__':
    os.makedirs(f'{paths.WORK}/out_q2', exist_ok=True)
    sig = gen_q2(); sig['engine'] = 'Q2_LONG_TOP10'
    print('Q2* сигналів:', len(sig['qs']), 'монет:', len(set(sig['sid'])))
    for sc in Q.SCENS:
        Q.simulate(sig, sc).to_csv(f'{paths.WORK}/out_q2/trades_{sc}.csv', index=False)
        s, rows, ded = per_year(f'{paths.WORK}/out_q2', 'Q2_LONG_TOP10', sc, min_turn=2e6)
        yrs = ' | '.join(f'{y}: n={n} avgR={a:+.3f} ΣR={sr:+.0f}' for y, (n, a, sr) in rows.items())
        print(f'{sc:15s} n={s["n"]:4d} fill={s["fill"]:.0f}% WR={s["wr"]:.1f}% avgR={s["avgR"]:+.3f}±{s["se"]:.3f} PF={s["pf"]:.2f} ΣR={s["sumR"]:+.0f}  | {yrs}')
