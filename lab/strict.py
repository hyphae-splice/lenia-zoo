"""Stricter robustness score.
 - three random starts instead of two
 - must be bounded and steady over steps 2,000-3,000 (was 1,000-1,500)
 - standard wound at step 3,000, then 1,500 steps to recover (was 1,000)
 - shifted-copy control: the step-3,000 body moved by (13, 29) cells must stay
   bounded and within 30% of its mass for 1,500 steps (catches rounding fragility)
fit = (formed + healed) / 6, halved if the shifted copy fails."""
import numpy as np, pickle, sys, time, json
from multiprocessing import Pool
from lenia import *
from robust import wound, bounded, niche, SPEED_BINS, COUNT_BINS

S = 3


def strict_score(G, seeds):
    B = len(G); g = np.repeat(G, S, 0); sd = seeds.ravel()
    M = B * S
    formed = np.zeros(M, bool); healed = np.zeros(M, bool)
    spd = np.zeros(M); nb = np.zeros(M, int); Apre = np.zeros((M, C, N, N), np.float32); mpre = np.zeros(M)
    A, st, _ = rollout(g, sd, steps=300)
    live = np.where((st['area'] > 0.002) & (st['extent'] < 0.5))[0]
    if len(live):
        A1, st1, _ = rollout(g[live], None, steps=1200, A0=A[live])
        k = bounded(st1)
        live = live[k]; A1 = A1[k]
    if len(live):
        A2, st2, _ = rollout(g[live], None, steps=1500, A0=A1)
        k = bounded(st2)
        live = live[k]; A2 = A2[k]
        formed[live] = True; spd[live] = st2['speed'][k]; Apre[live] = A2
        mpre[live] = A2.sum((1, 2, 3)); nb[live] = [count_bodies(a.sum(0)) for a in A2]
    if len(live):
        A3, st3, _ = rollout(g[live], None, steps=1500, A0=wound(A2))
        r = A3.sum((1, 2, 3)) / (mpre[live] + 1e-9)
        healed[live] = bounded(st3) & (r > 0.6) & (r < 1.6)
    # shifted-copy control, one per candidate (first seed that formed)
    shift_ok = np.zeros(B, bool); first = -np.ones(B, int)
    for b in range(B):
        f = np.where(formed[b * S:(b + 1) * S])[0]
        if len(f): first[b] = b * S + f[0]
    has = np.where(first >= 0)[0]
    if len(has):
        idx = first[has]
        As, sts, _ = rollout(G[has], None, steps=1500, A0=np.roll(Apre[idx], (13, 29), (2, 3)))
        rr = As.sum((1, 2, 3)) / (mpre[idx] + 1e-9)
        shift_ok[has] = bounded(sts) & (np.abs(rr - 1) < 0.3)
    out = []
    for b in range(B):
        sl = slice(b * S, (b + 1) * S)
        fit = (formed[sl].sum() + healed[sl].sum()) / (2 * S) * (1.0 if shift_ok[b] else 0.5)
        j = first[b] if first[b] >= 0 else b * S
        out.append(dict(fit=float(fit), formed=int(formed[sl].sum()), healed=int(healed[sl].sum()), shift=bool(shift_ok[b]),
                        speed=float(spd[j]), nb=int(nb[j]), A=(Apre[j] * 255).astype(np.uint8), seed=int(sd[j])))
    return out


def work(args):
    return strict_score(*args)


def score_many(pool, G, seeds0, rng, chunk=8):
    seeds = np.stack([seeds0, rng.integers(0, 2**31, len(G)), rng.integers(0, 2**31, len(G))], 1)
    jobs = [(G[i:i + chunk], seeds[i:i + chunk]) for i in range(0, len(G), chunk)]
    return sum(pool.map(work, jobs), [])


if __name__ == '__main__':
    mode = sys.argv[1]
    rng = np.random.default_rng(5)
    pool = Pool(2)
    if mode == 'panel':
        panel = pickle.load(open('panel.pkl', 'rb'))          # list of dict(key, name, g, seed)
        G = np.array([p['g'] for p in panel]); sd = np.array([p['seed'] for p in panel])
        t = time.time(); res = score_many(pool, G, sd, rng)
        out = {p['key']: {k: v for k, v in r.items() if k != 'A'} for p, r in zip(panel, res)}
        json.dump(out, open('strict_panel.json', 'w'), indent=0)
        pickle.dump([dict(p, **r) for p, r in zip(panel, res)], open('strict_panel.pkl', 'wb'))
        for p, r in zip(panel, res): print(p['key'], p['name'], r['fit'], r['formed'], r['healed'], r['shift'])
        print('sec', round(time.time() - t))
    else:                                                    # MAP-Elites with the strict score
        budget = float(sys.argv[2]); t0 = time.time()
        seedpop = [p for p in pickle.load(open('strict_panel.pkl', 'rb')) if p['fit'] > 0]
        arch = {}
        def add(G, res, src, it):
            n = 0
            for g, r in zip(G, res):
                if r['formed'] == 0: continue
                key = niche(r['speed'], r['nb']); cur = arch.get(key)
                if cur is None or r['fit'] > cur['fit']:
                    arch[key] = dict(r, g=g, src=src, t=it); n += 1
            return n
        add([p['g'] for p in seedpop], seedpop, 'panel', 0)
        it = 0; log = []
        while time.time() - t0 < budget:
            it += 1
            keys = list(arch); par = [arch[keys[i]] for i in rng.integers(0, len(keys), 16)]
            G = np.array([p['g'] for p in par]); m = rng.random(G.shape) < 0.25
            G = np.clip(G + m * rng.normal(0, 0.06, G.shape), 0, 1)
            res = score_many(pool, G, np.array([p['seed'] for p in par]), rng)
            n = add(G, res, 'mut', it)
            fits = [a['fit'] for a in arch.values()]
            log.append((it, len(arch), n, round(time.time() - t0), round(float(np.mean(fits)), 3), sum(f >= 0.99 for f in fits)))
            print(*log[-1], flush=True)
            pickle.dump(dict(arch=arch, log=log), open('strict_elites.pkl', 'wb'))
