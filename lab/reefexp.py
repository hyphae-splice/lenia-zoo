"""Reef pairs: two species placed side by side in one world, at three coupling
strengths. Who coexists, who displaces whom?"""
import numpy as np, pickle, sys, itertools
from multiprocessing import Pool
from scipy import ndimage
from lenia import *
from reef import Reef, place, crop_body

STEPS = 3000
SPEC = pickle.load(open('reefspecies.pkl', 'rb'))    # key -> dict(p, body)


def classify(r0, r1, cover):
    def one(r):
        if r < 0.05: return 'gone'
        if r > 3: return 'boom'
        return 'ok'
    a, b = one(r0), one(r1)
    if cover > 0.5: return 'takeover'
    if a == 'ok' and b == 'ok': return 'coexist'
    if a == 'gone' and b == 'gone': return 'both die'
    if a == 'gone': return 'B wins'
    if b == 'gone': return 'A wins'
    return 'growth'


def job(args):
    ka, kb, lam = args
    pa, pb = SPEC[ka], SPEC[kb]
    items = [(ka, 0, 40.0, 40.0), (kb, 0, 88.0, 88.0)]
    A = np.stack([place(N, [(pa['body'], 40, 40, 0)]), place(N, [(pb['body'], 88, 88, 0)])])
    m0 = A.sum((1, 2, 3))
    R = Reef([pa['p'], pb['p']], A, lam)
    # solo controls: each species alone, same start (does the partner make a difference?)
    R.run(STEPS)
    ms = R.A.sum((1, 2, 3)); cover = float((R.A.sum(0).max(0) > 0.1).mean())
    r = ms / (m0 + 1e-9)
    return dict(a=ka, b=kb, lam=lam, items=items, ratio=r.tolist(), cover=cover, cls=classify(r[0], r[1], cover),
                final=(np.clip(R.A, 0, 1) * 255).astype(np.uint8))


def solo(k):
    p = SPEC[k]
    A = place(N, [(p['body'], 64, 64, 0)])[None]
    m0 = A.sum()
    R = Reef([p['p']], A, 0.0); R.run(STEPS)
    return k, float(R.A.sum() / m0), float((R.A.sum(0).max(0) > 0.1).mean())


if __name__ == '__main__':
    keys = list(SPEC)
    jobs = [(a, b, lam) for a, b in itertools.combinations(keys, 2) for lam in (0.0, 0.5, 1.0)]
    with Pool(2) as pool:
        solos = pool.map(solo, keys)
        res = pool.map(job, jobs)
    pickle.dump(dict(res=res, solos=solos), open('reefexp.pkl', 'wb'))
    print('solo', solos)
    for r in res: print(r['a'], r['b'], r['lam'], r['cls'], np.round(r['ratio'], 2), round(r['cover'], 2))
