"""Robustness-driven quality-diversity search (MAP-Elites).

Fitness: does the rule self-assemble a bounded, persistent pattern from more
than one random start, and does that pattern recover from a standard wound?
Niches: speed bin x body-count bin.
"""
import numpy as np, pickle, time, sys
from multiprocessing import Pool
from scipy import ndimage
from lenia import *

SPEED_BINS = [0.05, 0.2, 0.5, 1.0]          # -> 5 bins
COUNT_BINS = [1.5, 3.5, 8.5]                # 1 | 2-3 | 4-8 | 9+
H1, H2 = 1500, 1000                         # pre-wound horizon, post-wound horizon


def wound(A, frac=0.6, rng=None):
    """cut a disc of radius frac*body radius at the densest point. A: [B,C,n,n]"""
    A = A.copy(); n = A.shape[-1]
    y, x = np.mgrid[0:n, 0:n]
    for i in range(len(A)):
        tot = A[i].sum(0)
        if tot.sum() < 1: continue
        lab, k = ndimage.label(tot > 0.1)
        if k == 0: continue
        sizes = ndimage.sum(np.ones_like(tot), lab, range(1, k + 1))
        big = 1 + int(np.argmax(sizes))
        r = max(3.0, frac * np.sqrt(sizes[big - 1] / np.pi))
        cy, cx = ndimage.center_of_mass(tot * (lab == big))
        dy = (y - cy + n / 2) % n - n / 2; dx = (x - cx + n / 2) % n - n / 2
        A[i][:, dy * dy + dx * dx < r * r] = 0
    return A


def bodies(A):
    return np.array([count_bodies(a.sum(0)) for a in A])


def bounded(st):
    return ((st['extent'] < 0.35) & (st['area'] > 0.002) & (st['mass_cv'] < 0.3)
            & (np.abs(st['mass_drift']) < 0.35))


def niche(speed, nb):
    return int(np.searchsorted(SPEED_BINS, speed)), int(np.searchsorted(COUNT_BINS, nb))


def score(G, seeds):
    """G: [B,GLEN], seeds: [B,S]. returns per-candidate dict."""
    B, S = seeds.shape
    g = np.repeat(G, S, 0); sd = seeds.ravel()
    # cheap cull first
    A, st, _ = rollout(g, sd, steps=300)
    ok = (st['area'] > 0.002) & (st['extent'] < 0.5)
    alive = np.zeros(B * S, bool); rec = np.zeros(B * S, bool)
    spd = np.zeros(B * S); nb = np.zeros(B * S, int); ratio = np.zeros(B * S)
    keep = np.where(ok)[0]
    Apre = np.zeros((B * S, C, N, N), np.uint8)
    if len(keep):
        A1, st1, _ = rollout(g[keep], None, steps=H1 - 300, A0=A[keep])
        a1 = bounded(st1)
        alive[keep] = a1
        spd[keep] = st1['speed']; nb[keep] = bodies(A1)
        Apre[keep] = (A1 * 255).astype(np.uint8)
        k2 = np.where(a1)[0]
        if len(k2):
            m0 = A1[k2].sum((1, 2, 3))
            A2, st2, _ = rollout(g[keep[k2]], None, steps=H2, A0=wound(A1[k2]))
            m2 = A2.sum((1, 2, 3)); r = m2 / (m0 + 1e-9)
            ratio[keep[k2]] = r
            rec[keep[k2]] = bounded(st2) & (r > 0.6) & (r < 1.6)
    out = []
    for b in range(B):
        sl = slice(b * S, (b + 1) * S)
        f = (alive[sl].sum() + rec[sl].sum()) / (2 * S)
        j = b * S + int(np.argmax(alive[sl]))      # describe by the first live seed
        out.append(dict(fit=float(f), alive=alive[sl].tolist(), rec=rec[sl].tolist(),
                        ratio=ratio[sl].tolist(), speed=float(spd[j]), nb=int(nb[j]),
                        A=Apre[j], seed=int(seeds[b, int(np.argmax(alive[sl]))])))
    return out


def work(args):
    G, seeds = args
    return score(G, seeds)


if __name__ == '__main__':
    budget = float(sys.argv[1])            # seconds
    S = 2
    rng = np.random.default_rng(int(time.time()))
    try:
        st = pickle.load(open('elites.pkl', 'rb')); arch, log = st['arch'], st['log']
        print('resume', len(arch), flush=True)
    except FileNotFoundError:
        arch, log = {}, []
        pop = pickle.load(open('illum.pkl', 'rb'))['pop']
        queue = [(p['g'], p['seed']) for p in pop]
    pool = Pool(2); t0 = time.time(); it = 0

    def add(G, seeds, res, src):
        n_new = 0
        for gg, r in zip(G, res):
            if r['fit'] == 0 or not any(r['alive']): continue
            key = niche(r['speed'], r['nb'])
            cur = arch.get(key)
            if cur is None or r['fit'] > cur['fit'] or (r['fit'] == cur['fit'] and rng.random() < 0.3):
                arch[key] = dict(r, g=gg, src=src, t=it); n_new += 1
        return n_new

    if not arch:
        # seed the archive with the illumination population (original seed + one new)
        for k in range(0, len(queue), 16):
            chunk = queue[k:k + 16]
            G = np.array([c[0] for c in chunk])
            seeds = np.stack([[c[1] for c in chunk], rng.integers(0, 2**31, len(chunk))], 1)
            res = sum(pool.map(work, [(G[:8], seeds[:8]), (G[8:], seeds[8:])]), [])
            n = add(G, seeds, res, 'illum')
            log.append((it, 'seed', len(arch), n, round(time.time() - t0)))
            print(*log[-1], flush=True)
            pickle.dump(dict(arch=arch, log=log), open('elites.pkl', 'wb'))
            if time.time() - t0 > budget: break
    while time.time() - t0 < budget:
        it += 1
        keys = list(arch)
        par = [arch[keys[i]] for i in rng.integers(0, len(keys), 16)]
        G = np.array([p['g'] for p in par])
        m = rng.random(G.shape) < 0.25
        G = np.clip(G + m * rng.normal(0, 0.06, G.shape), 0, 1)
        seeds = np.stack([[p['seed'] for p in par], rng.integers(0, 2**31, 16)], 1)
        res = sum(pool.map(work, [(G[:8], seeds[:8]), (G[8:], seeds[8:])]), [])
        n = add(G, seeds, res, 'mut')
        fits = sorted(round(a['fit'], 2) for a in arch.values())
        log.append((it, 'mut', len(arch), n, round(time.time() - t0), float(np.mean(fits))))
        print(*log[-1], flush=True)
        pickle.dump(dict(arch=arch, log=log), open('elites.pkl', 'wb'))
