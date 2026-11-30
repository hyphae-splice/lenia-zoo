"""Look for rules where cells divide and die in balance: a population of several
separate bodies that neither dies out nor fills the world.
(mu+lambda) evolution starting from the two divider species and their neighbours."""
import numpy as np, pickle, time, sys
from multiprocessing import Pool
from scipy import ndimage
from lenia import *

HOR = 3000


def evalg(args):
    G, seeds = args
    A, st, snaps = rollout(G, seeds, steps=HOR, snaps=(1000, 2000))
    out = []
    for i in range(len(G)):
        nbs = [count_bodies(s[i].sum(0)) for s in (snaps[1000], snaps[2000], A)]
        ext = float(st['extent'][i]); drift = float(st['mass_drift'][i]); cv = float(st['mass_cv'][i])
        act = float(st['activity'][i])
        alive = st['mass'][i] > 1
        # balanced: several bodies all along, bounded mass in the last half, space left over
        bal = alive and min(nbs) >= 3 and ext < 0.6 and abs(drift) < 0.15 and cv < 0.15
        # continuous score for selection
        s = (min(min(nbs), 12) / 12) * max(0, 1 - ext / 0.6) * max(0, 1 - abs(drift) / 0.3) * (alive * 1.0)
        s *= min(1.0, act / 0.002) if act > 0 else 0          # reward ongoing activity (turnover)
        out.append(dict(score=float(s), bal=bool(bal), nbs=nbs, ext=ext, drift=drift, act=act,
                        mass=float(st['mass'][i]), A=(A[i] * 255).astype(np.uint8), seed=int(seeds[i])))
    return out


if __name__ == '__main__':
    budget = float(sys.argv[1])
    pop0 = pickle.load(open('illum.pkl', 'rb'))['pop']
    rng = np.random.default_rng(3)
    start = [168, 294, 126, 129, 169, 276, 21, 41]          # dividers and multi-body packs from round 1
    P = [dict(g=pop0[i]['g'], seed=pop0[i]['seed'], src=i) for i in start]
    pool = Pool(2); t0 = time.time(); hist = []; best = []
    G = np.array([p['g'] for p in P]); S = np.array([p['seed'] for p in P])
    res = sum(pool.map(evalg, [(G[:4], S[:4]), (G[4:], S[4:])]), [])
    for p, r in zip(P, res): p.update(r)
    gen = 0
    while time.time() - t0 < budget:
        gen += 1
        P.sort(key=lambda p: -p['score'])
        par = P[:6]
        kids = []
        for k in range(8):
            a = par[rng.integers(0, len(par))]
            g = a['g'].copy()
            if rng.random() < 0.3:                          # crossover with another parent
                b = par[rng.integers(0, len(par))]; m = rng.random(GLEN) < 0.5; g[m] = b['g'][m]
            m = rng.random(GLEN) < 0.2
            g = np.clip(g + m * rng.normal(0, 0.05, GLEN), 0, 1)
            kids.append(dict(g=g, seed=a['seed'] if rng.random() < 0.5 else int(rng.integers(0, 2**31)), src=a['src']))
        G = np.array([p['g'] for p in kids]); S = np.array([p['seed'] for p in kids])
        res = sum(pool.map(evalg, [(G[:4], S[:4]), (G[4:], S[4:])]), [])
        for p, r in zip(kids, res): p.update(r)
        best += [p for p in kids if p['bal']]
        P = sorted(P[:6] + kids, key=lambda p: -p['score'])[:10]
        hist.append((gen, round(P[0]['score'], 3), sum(p['bal'] for p in P), len(best), round(time.time() - t0)))
        print(*hist[-1], P[0]['nbs'], round(P[0]['ext'], 2), round(P[0]['drift'], 3), flush=True)
        pickle.dump(dict(P=P, best=best, hist=hist), open('divide.pkl', 'wb'))
