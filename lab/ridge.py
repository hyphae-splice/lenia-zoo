"""Ridge walk around the Ring glider: mutate a known glider's rules a little, run
from its adult body, keep the variant only if it still glides as one body.
Parents are biased toward the extremes of speed and size, so the walk spreads out."""
import numpy as np, pickle, sys, time
from multiprocessing import Pool
from lenia import *

V = pickle.load(open('verify.pkl', 'rb')); pop = pickle.load(open('illum.pkl', 'rb'))['pop']
KG = K * NK                                  # only kernel genes mutate; init genes are irrelevant here


def glides(A, st):
    nb = count_bodies(A.sum(0))
    ok = (nb == 1 and st['speed'] > 0.3 and st['extent'] < 0.35 and st['mass_cv'] < 0.3
          and abs(st['mass_drift']) < 0.35 and st['mass'] > 5)
    return ok, nb


def work(args):
    G, A0 = args
    A, st, _ = rollout(G, None, steps=1000, A0=A0)
    out = []
    for i in range(len(G)):
        s = {k: float(v[i]) for k, v in st.items()}
        ok, nb = glides(A[i], s)
        out.append(dict(ok=ok, nb=nb, speed=s['speed'], area=s['area'], mass=s['mass'], A=A[i].astype(np.float32)))
    return out


if __name__ == '__main__':
    budget = float(sys.argv[1]); rng = np.random.default_rng(11)
    j = V['ids'].index(19)
    nodes = [dict(g=pop[19]['g'].copy(), A=np.clip(V['final'][j], 0, 1).astype(np.float32), speed=1.0, area=0.0, mass=0, parent=-1, step=0)]
    pool = Pool(2); t0 = time.time(); rnd = 0; tried = 0
    while time.time() - t0 < budget:
        rnd += 1
        sp = np.array([n['speed'] for n in nodes]); ar = np.array([n['area'] for n in nodes]) + 1e-4
        # parents: extremes of speed and size, plus uniform picks
        cand = [int(np.argmax(sp)), int(np.argmin(sp)), int(np.argmax(ar)), int(np.argmin(ar))]
        cand += list(rng.integers(0, len(nodes), 12))
        G = []; A0 = []
        for c in cand:
            g = nodes[c]['g'].copy(); m = np.zeros(GLEN, bool); m[:KG] = rng.random(KG) < 0.2
            sig = rng.choice([0.02, 0.04, 0.08])
            g = np.clip(g + m * rng.normal(0, sig, GLEN), 0, 1)
            G.append(g); A0.append(nodes[c]['A'])
        G = np.array(G); A0 = np.array(A0); tried += len(G)
        res = sum(pool.map(work, [(G[:8], A0[:8]), (G[8:], A0[8:])]), [])
        acc = 0
        for c, g, r in zip(cand, G, res):
            if r['ok']:
                nodes.append(dict(g=g, A=r['A'], speed=r['speed'], area=r['area'], mass=r['mass'], parent=c, step=nodes[c]['step'] + 1)); acc += 1
        sp = np.array([n['speed'] for n in nodes[1:]] or [0]); ar = np.array([n['area'] for n in nodes[1:]] or [0])
        print(rnd, tried, len(nodes), acc, 'speed %.2f-%.2f' % (sp.min(), sp.max()), 'area %.4f-%.4f' % (ar.min(), ar.max()), round(time.time() - t0), flush=True)
        if rnd % 5 == 0: pickle.dump(dict(nodes=nodes, tried=tried), open('ridge.pkl', 'wb'))
    pickle.dump(dict(nodes=nodes, tried=tried), open('ridge.pkl', 'wb'))
