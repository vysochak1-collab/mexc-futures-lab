"""Q1* на нових 3-річних даних: сигнали -> 5 сценаріїв виконання реплею -> CSV у форматі застосунку -> статистика з фандингом."""
import sys, os, json
import paths
import numpy as np, pandas as pd
sys.argv = ['x', f'{paths.WORK}/out_q1', paths.DATA, paths.RES]
sys.path.insert(0, paths.TOOLS)
import analyze_v281 as A
import data5 as D, q1lib as Q

def run_variant(name, outdir, **kw):
    os.makedirs(outdir, exist_ok=True)
    sig = Q.gen_breakout(**{k: v for k, v in kw.items() if k not in ('maxh', 'trmult')})
    sig['engine'] = name
    for sc in Q.SCENS:
        df = Q.simulate(sig, sc, maxh=kw.get('maxh', 240), trmult=kw.get('trmult', 2.6))
        df.to_csv(f'{outdir}/trades_{sc}.csv', index=False)
    return sig

def per_year(OUT, eng, sc, min_turn=2e6, col='Rnet'):
    A.OUT = OUT
    d = A.load(sc)
    u = d[(d.turn24 >= min_turn)]
    ded = A.dedupe(u)
    ded = ded[ded.engine == eng]
    s = A.stats(ded, col)
    rows = {}
    for y, g in ded.groupby('year'):
        x = A.stats(g, col); rows[int(y)] = (x['n'], x['avgR'], x['sumR']) if x else (0, 0, 0)
    return s, rows, ded

if __name__ == '__main__':
    sig = run_variant('Q1_SHORT_BO', f'{paths.WORK}/out_q1', N=30, vzmin=1.5, d=-1, gate='btc', incl_maj=False)
    print('сигналів Q1* (до cooldown/одна позиція на монету):', len(sig['qs']), 'монет:', len(set(sig['sid'])))
    for sc in Q.SCENS:
        s, rows, ded = per_year(f'{paths.WORK}/out_q1', 'Q1_SHORT_BO', sc)
        yrs = ' | '.join(f'{y}: n={n} avgR={a:+.3f} ΣR={sr:+.0f}' for y, (n, a, sr) in rows.items())
        print(f'{sc:15s} n={s["n"]:4d} fill={s["fill"]:.0f}% WR={s["wr"]:.1f}% avgR(з фандингом)={s["avgR"]:+.3f}±{s["se"]:.3f} PF={s["pf"]:.2f} ΣR={s["sumR"]:+.0f}  holdMed={s["medHold"]:.0f}год')
        print('     ' + yrs)
