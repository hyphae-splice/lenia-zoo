"""Ring glider neighbourhood: change one physical parameter at a time, run from the
adult glider, and classify what happens."""
import numpy as np, pickle, sys, copy
from multiprocessing import Pool
from scipy import ndimage
from lenia import *

V = pickle.load(open('verify.pkl', 'rb'))
pop = pickle.load(open('illum.pkl', 'rb'))['pop']
ID = int(sys.argv[1]) if len(sys.argv) > 1 else 19
j = V['ids'].index(ID)
A0 = np.clip(V['final'][j], 0, 1).astype(np.float32)
P0 = decode(pop[ID]['g'][None])
active = [k for k in range(K) if P0['h'][0, k] > 0]
MULT = [0.8, 0.9, 0.95, 0.98, 1.02, 1.05, 1.1, 1.2]
HMULT = [0.0, 0.5, 0.8, 0.9, 1.1, 1.25, 1.5, 2.0]
STEPS = 1000

variants = []                       # (param, kernel, mult)
for k in active:
    for name in ('mu', 'sigma', 'r'):
        for m in MULT: variants.append((name, k, m))
    for m in HMULT: variants.append(('h', k, m))
for m in MULT: variants.append(('R', -1, m))
variants.append(('base', -1, 1.0))


def make_p(vs):
    p = {key: np.repeat(P0[key], len(vs), 0).copy() for key in ('mu', 'sigma', 'h', 'r', 'b', 'R')}
    for i, (name, k, m) in enumerate(vs):
        if name == 'R': p['R'][i] *= m
        elif name != 'base': p[name][i, k] *= m
    return p


def classify(A, st):
    nb = count_bodies(A.sum(0))
    if st['mass'] < 1: return 'dies', nb
    if st['extent'] > 0.35 or st['area'] > 0.3: return 'floods', nb
    if st['mass_cv'] > 0.3 or abs(st['mass_drift']) > 0.35: return 'unstable', nb
    if nb == 1 and st['speed'] > 0.3: return 'glides', nb
    if nb == 1 and st['speed'] <= 0.1: return 'stops', nb
    if nb > 1: return 'splits', nb
    return 'slows', nb


def work(vs):
    p = make_p(vs)
    A = np.repeat(A0[None], len(vs), 0)
    A, st, _ = rollout_p(p, A, STEPS)
    out = []
    for i in range(len(vs)):
        s = {key: float(st[key][i]) for key in st}
        c, nb = classify(A[i], s)
        out.append(dict(v=vs[i], cls=c, nb=int(nb), speed=s['speed'], mass=s['mass'],
                        A=(A[i] * 255).astype(np.uint8)))
    return out


if __name__ == '__main__':
    chunks = [variants[i:i + 24] for i in range(0, len(variants), 24)]
    with Pool(2) as pool:
        res = sum(pool.map(work, chunks), [])
    pickle.dump(dict(id=ID, active=active, P0=P0, res=res, MULT=MULT, HMULT=HMULT), open(f'sweep{ID}.pkl', 'wb'))
    from collections import Counter
    print(Counter(r['cls'] for r in res))
    base = [r for r in res if r['v'][0] == 'base'][0]; print('base', base['cls'], base['speed'])
    for r in res:
        if r['cls'] != 'glides': print(r['v'], r['cls'], r['nb'], round(r['speed'], 2))
