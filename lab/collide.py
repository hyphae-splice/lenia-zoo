"""Collision experiments. Same-species: two copies of a glider in one field.
Mixed-species: the Reef engine with full cross-sensing (lam=1) and half (lam=0.5)."""
import numpy as np, pickle
from multiprocessing import Pool
from scipy import ndimage
from lenia import *
from reef import Reef, place, crop_body

V = pickle.load(open('verify.pkl', 'rb')); pop = pickle.load(open('illum.pkl', 'rb'))['pop']
n = N; D = 34; STEPS = 1500; SNAP = (0, 200, 300, 400, 600, 1000, 1500)


def species(i, late=True):
    p = decode(pop[i]['g'][None])
    A = np.clip(V['final'][V['ids'].index(i)], 0, 1) if late else pop[i]['A'].astype(np.float32) / 255
    return p, crop_body(A.astype(np.float32))


def velocity(p, body, rots=(0, 1, 2, 3)):
    """unit direction of travel for each 90-degree rotation of the body"""
    A = np.stack([place(n, [(body, n / 2, n / 2, r)]) for r in rots])
    pp = {k: np.repeat(v, len(rots), 0) for k, v in p.items()}
    c0 = centroid(A); A, st, _ = rollout_p(pp, A, 300); c1 = centroid(A)
    d = (c1 - c0 + n / 2) % n - n / 2
    return d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9), np.linalg.norm(d, axis=1) / 30


def run_reef(ps, A, lam):
    R = Reef(ps, A, lam); snaps = {}
    for t in range(STEPS + 1):
        if t in SNAP: snaps[t] = (np.clip(R.A, 0, 1) * 255).astype(np.uint8)
        if t < STEPS: R.step()
    return R.A, snaps


def outcome(Afinal, m0):
    """Afinal [S,C,n,n] per-species fields"""
    tot = Afinal.sum(0)
    nb = count_bodies(tot.sum(0))
    ms = Afinal.sum((1, 2, 3))
    return dict(nb=int(nb), mass=ms.tolist(), ratio=(ms / (m0 + 1e-9)).tolist(),
                cover=float((tot.max(0) > 0.1).mean()))


def scenario(args):
    name, sp, lam = args              # sp: list of (id, rot, start_yx)
    ps = [species(i)[0] for i, _, _ in sp]
    bodies = [species(i)[1] for i, _, _ in sp]
    same = len(set(i for i, _, _ in sp)) == 1
    if same:                          # one field holding all copies
        A = place(n, [(b, y, x, r) for b, (i, r, (y, x)) in zip(bodies, sp)])[None]
        ps = ps[:1]; m0 = np.array([A.sum()])
    else:
        A = np.stack([place(n, [(b, y, x, r)]) for b, (i, r, (y, x)) in zip(bodies, sp)])
        m0 = A.sum((1, 2, 3))
    Af, snaps = run_reef(ps, A, lam)
    return dict(name=name, sp=sp, lam=lam, same=same, out=outcome(Af, m0), snaps=snaps)


if __name__ == '__main__':
    M = np.array([n / 2, n / 2])
    jobs = []
    for gid, label in ((19, 'Ring glider'), (134, 'Rosette drifter')):
        p, body = species(gid)
        u, spd = velocity(p, body)
        print(label, 'directions', u.round(2), 'speed px/step', spd.round(3))
        perp = np.array([-u[0][1], u[0][0]])
        for off in (0, 4, 8, 14):
            a = M - u[0] * D; b = M - u[2] * D + perp * off
            jobs.append((f'{label}: head-on, offset {off}', [(gid, 0, tuple(a)), (gid, 2, tuple(b))], 1.0))
        a = M - u[0] * D; b = M - u[1] * D
        jobs.append((f'{label}: crossing at 90°', [(gid, 0, tuple(a)), (gid, 1, tuple(b))], 1.0))
        a = M - u[0] * D; b = M - u[0] * (D - 22)
        jobs.append((f'{label}: tailgating', [(gid, 0, tuple(a)), (gid, 0, tuple(b))], 1.0))
    # mixed species: the ring glider meets others, at two coupling strengths
    p, body = species(19); u, _ = velocity(p, body, (0,))
    for other, label in ((208, 'Trefoil'), (134, 'Rosette drifter'), (191, 'small ring'), (2, 'Bead worm')):
        for lam in (1.0, 0.5):
            jobs.append((f'Ring glider into {label}, λ={lam}', [(19, 0, tuple(M - u[0] * D)), (other, 0, tuple(M))], lam))
    with Pool(2) as pool:
        res = pool.map(scenario, jobs)
    pickle.dump(res, open('collide.pkl', 'wb'))
    for r in res:
        o = r['out']; print(r['name'], '| bodies', o['nb'], '| mass ratio', np.round(o['ratio'], 2), '| cover', round(o['cover'], 3))
