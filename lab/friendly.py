"""Reef-friendliness: every pair of a set of robust species shares a world for 3,000
steps at sensing 0.5 and 1.0. A pair is friendly at a given sensing if both keep
40-250% of their starting mass and the world is less than half covered.
Friendliness of a species = number of partners it is friendly with (at both sensings).
Then look for the largest group that is friendly pairwise, and test it together."""
import numpy as np, pickle, itertools, sys
from multiprocessing import Pool
from lenia import *
from reef import Reef, place

SP = pickle.load(open('friend_species.pkl', 'rb'))      # key -> dict(name, p, body)
POS = [(40, 40), (88, 88), (40, 88), (88, 40)]


def ok(r, cover): return all(0.4 <= x <= 2.5 for x in r) and cover < 0.5


def run(keys, lam, steps=3000):
    A = np.stack([place(N, [(SP[k]['body'], *POS[i], 0)]) for i, k in enumerate(keys)])
    m0 = A.sum((1, 2, 3)); R = Reef([SP[k]['p'] for k in keys], A, lam)
    R.run(steps)
    r = (R.A.sum((1, 2, 3)) / (m0 + 1e-9)).tolist(); cover = float((R.A.sum(0).max(0) > 0.1).mean())
    return dict(keys=list(keys), lam=lam, ratio=r, cover=cover, ok=ok(r, cover), final=(np.clip(R.A, 0, 1) * 255).astype(np.uint8))


def job(a): return run(*a)


if __name__ == '__main__':
    keys = list(SP)
    with Pool(2) as pool:
        solos = pool.map(job, [((k,), 0.0) for k in keys])
        pairs = pool.map(job, [(p, lam) for p in itertools.combinations(keys, 2) for lam in (0.5, 1.0)])
    solo_ok = {s['keys'][0]: s['ok'] for s in solos}
    friend = {}
    for p in itertools.combinations(keys, 2):
        rs = [x for x in pairs if tuple(x['keys']) == p]
        friend[p] = all(x['ok'] for x in rs)
    deg = {k: sum(friend[p] for p in friend if k in p) for k in keys}
    best = []
    for size in range(len(keys), 2, -1):
        for grp in itertools.combinations([k for k in keys if solo_ok[k]], size):
            if all(friend[p] for p in itertools.combinations(grp, 2)): best.append(grp)
        if best: break
    print('solo', {k: (solo_ok[k], [round(x, 2) for x in s['ratio']]) for k, s in zip(keys, solos)})
    print('friendliness', sorted(deg.items(), key=lambda x: -x[1]))
    print('largest friendly groups (size %d):' % (len(best[0]) if best else 0), best[:6])
    groups = []
    with Pool(2) as pool:
        tests = pool.map(job, [(g[:4], lam, 4000) for g in best[:6] for lam in (0.5, 1.0)])
    for t in tests: print('group test', t['keys'], t['lam'], t['ok'], [round(x, 2) for x in t['ratio']], round(t['cover'], 2))
    pickle.dump(dict(solos=solos, pairs=pairs, friend=friend, deg=deg, best=best, tests=tests), open('friendly.pkl', 'wb'))
