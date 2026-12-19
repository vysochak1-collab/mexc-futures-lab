"""Плацебо-тест на нових даних: ті самі монети, ті самі правила виходу й ворота, але дата входу зсунута на ±3…30 діб.
Якщо справжні угоди не кращі за зсунуті — «сигнал» не дає переваги в часі, лише beta/дрейф."""
import sys, numpy as np
import data5 as D, q1lib as Q, topk5 as TK

def nonoverlap_arrays(r):
    """одна позиція на монету: подія відкидається, якщо вхід раніше виходу попередньої прийнятої (за індексами барів)"""
    order = np.lexsort((r['qs'], r['sid'])); keep = np.zeros(len(order), bool); last = {}
    for k in order:
        s = int(r['sid'][k])
        if int(r['qs'][k]) + 1 > last.get(s, -1):
            keep[k] = True; last[s] = int(r['j'][k]) if r['filled'][k] else int(r['qs'][k]) + 1
    return keep

def stat(sig, sc='market_normal', **kw):
    r = Q.simulate(sig, sc, arrays_only=True, **kw)
    keep = nonoverlap_arrays(r) & r['filled']
    R = r['R'][keep]
    return len(R), (R.mean() if len(R) else 0.0), R.sum(), r, keep

def placebo(sig, K=200, seed=1, sc='market_normal', gate=None, topk=None, shifts=(3, 5, 7, 10, 14, 21, 30), min_turn=2e6):
    rng = np.random.default_rng(seed)
    qs0 = np.asarray(sig['qs']); n = len(qs0); sid = np.asarray(sig['sid']); d = np.asarray(sig['d'])
    gst = D.OFF[sid]; gend = D.OFF[sid + 1] - 1
    res = []
    for k in range(K):
        qn = qs0 + rng.choice(shifts, n) * 24 * rng.choice([-1, 1], n)
        def ok_of(q):
            qq = np.clip(q, gst + 250, gend - 5)
            ok = (q >= gst + 250) & (q <= gend - 5) & (D.GTURN[qq] >= min_turn)
            if gate == 'btc':
                ok &= np.where(d < 0, ~D.GBULLP[qq + 1], ~D.GBEARP[qq + 1])
            if topk is not None:
                ok &= TK.in_topk(sid, qq + 1, topk)
            return ok
        okm = ok_of(qn)
        for _ in range(3):
            bad = ~okm
            if not bad.any(): break
            q2 = qs0 + rng.choice(shifts, n) * 24 * rng.choice([-1, 1], n)
            ok2 = ok_of(q2)
            qn = np.where(bad & ok2, q2, qn); okm = okm | (bad & ok2)
        s2 = {kk: (np.asarray(v)[okm] if kk in ('sid', 'd', 'dist', 'turn24', 'rank') else v) for kk, v in sig.items() if kk not in ('qs', 't4', 'engine')}
        s2['qs'] = qn[okm]
        s2['turn24'] = D.GTURN[s2['qs']]
        nn, m, sr, _, _ = stat(s2, sc)
        res.append((nn, m, sr))
    return np.array(res)

if __name__ == '__main__':
    import q2_run
    out = {}
    for name, sig, gate, topk in [('Q1*', Q.gen_breakout(N=30, vzmin=1.5, d=-1, gate='btc', incl_maj=False), 'btc', None),
                                  ('Q2*', q2_run.gen_q2(), 'btc', 10)]:
        for sc in ('market_normal', 'realistic'):
            n0, m0, s0, _, _ = stat(sig, sc)
            pl = placebo(sig, K=200, sc=sc, gate=gate, topk=topk)
            p = (pl[:, 1] >= m0).mean()
            print(f'{name} {sc:14s} справжні: n={n0} avgR={m0:+.3f} ΣR={s0:+.0f} | плацебо (200 зсувів): avgR середнє {pl[:,1].mean():+.3f} σ {pl[:,1].std():.3f} 5–95%: [{np.quantile(pl[:,1],.05):+.3f}; {np.quantile(pl[:,1],.95):+.3f}] | частка плацебо ≥ справжнього: {p:.3f}', flush=True)
