"""ASAL illumination (paper Eq. 4 / App. B.3) with a hand-built embedding standing in for CLIP."""
import numpy as np, pickle, time, sys
from multiprocessing import Pool
from scipy import ndimage
from lenia import *; from stage import evaluate

def embed(A, st):
    """A: [C,n,n] float final state, st: stats dict of floats -> feature groups"""
    A = recentre(A[None])[0]; n = A.shape[-1]
    y, x = np.mgrid[0:n, 0:n] - n/2
    r = np.hypot(x, y); th = np.arctan2(y, x)
    tot = A.sum(0); M = tot.sum() + 1e-9
    rg = np.sqrt((tot * r**2).sum() / M)
    rb = np.minimum((r / (2.5*rg + 1e-9) * 10).astype(int), 10)
    prof = np.stack([ndimage.mean(A[c], rb, np.arange(10)) for c in range(C)]).ravel()
    ang = np.array([np.abs((tot * np.exp(1j*m*th)).sum()) / M for m in range(1, 7)])
    F = np.abs(np.fft.fftshift(np.fft.fft2(tot)))**2
    fb = np.minimum((r / 4).astype(int), 11)
    spec = np.log1p(ndimage.mean(F, fb, np.arange(1, 12)) / (F.sum() / n**2 + 1e-9))
    col = A.sum((1, 2)) / M
    ncomp = ndimage.label(tot > 0.15)[1]
    shape = np.array([np.log(M), np.log(st['area']), rg / np.sqrt(st['area'] * n * n), np.log1p(ncomp), tot.max()])
    if st['activity'] < 1e-3: st = dict(st, speed=0.0, wander=0.0)
    dyn = np.array([np.log1p(10*st['speed']), np.log1p(10*st['wander']), np.log1p(100*st['activity']), st['mass_cv']*10])
    return [np.nan_to_num(v) for v in (prof, ang, spec, col, shape, dyn)]

GW = [1.0, 1.0, 1.0, 1.5, 1.0, 1.5]   # group weights

def to_matrix(feats):
    """z-score each feature over population, weight groups equally"""
    out = []
    for gi in range(len(GW)):
        X = np.array([f[gi] for f in feats])
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        out.append(X * GW[gi] / np.sqrt(X.shape[1]))
    return np.concatenate(out, 1)

def work(args):
    g, seeds = args
    keep, A, st = evaluate(g, seeds)
    out = []
    if A is None: return out
    v = viable(st, hi=0.15)
    for j in np.where(v)[0]:
        s = {k: float(st[k][j]) for k in st}
        out.append(dict(g=g[keep[j]], seed=int(seeds[keep[j]]), A=(A[j]*255).astype(np.uint8), st=s, f=embed(A[j], s)))
    return out

def nn_dist(X):
    D = np.sqrt(((X[:, None] - X[None])**2).sum(-1)); np.fill_diagonal(D, np.inf)
    return D

if __name__ == '__main__':
    P = int(sys.argv[1]); iters = int(sys.argv[2])
    rng = np.random.default_rng(7)
    pop = []
    src = sum([pickle.load(open(f'rand{w}.pkl', 'rb')) for w in (0, 1)], []) + pickle.load(open('illum_broken.pkl', 'rb'))['pop'] + pickle.load(open('illum_r2.pkl', 'rb'))['pop']
    for d in src:
            if not (0.004 < d['st']['area'] < 0.15): continue
            if extent(d['A'][None].astype(np.float32)/255)[0] >= 0.3: continue
            A = d['A'].astype(np.float32)/255; d['f'] = embed(A, d['st']); d['seed'] = int(d['seed']); d['gen'] = 0; pop.append(d)
    print('init pop', len(pop), flush=True)
    pool = Pool(2); t0 = time.time(); hist = []
    for it in range(1, iters+1):
        idx = rng.integers(0, len(pop), 32)
        g = np.array([pop[i]['g'] for i in idx])
        mask = rng.random(g.shape) < 0.3
        g = np.clip(g + mask * rng.normal(0, 0.1, g.shape), 0, 1)
        seeds = np.array([pop[i]['seed'] if rng.random() < 0.7 else rng.integers(0, 2**31) for i in idx])
        kids = sum(pool.map(work, [(g[:16], seeds[:16]), (g[16:], seeds[16:])]), [])
        for k in kids: k['gen'] = it
        pop += kids
        # drop least-novel individuals (smallest nearest-neighbour distance) one at a time
        X = to_matrix([d['f'] for d in pop]); D = nn_dist(X)
        alive = np.ones(len(pop), bool)
        while alive.sum() > P:
            nn = np.where(alive[None], D, np.inf).min(1); nn[~alive] = np.inf
            alive[np.argmin(nn)] = False
        pop = [d for d, a in zip(pop, alive) if a]
        X = X[alive]; D = nn_dist(X)
        hist.append((it, len(kids), len(pop), float(D.min(1).mean())))
        if it % 5 == 0:
            print(*hist[-1], round(time.time()-t0), flush=True)
            pickle.dump(dict(pop=pop, hist=hist), open('illum.pkl', 'wb'))
    pickle.dump(dict(pop=pop, hist=hist), open('illum.pkl', 'wb'))
