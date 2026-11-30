"""Self-replicator search. Start every rule from ONE isolated body and reward:
 - many separate bodies by step 3,000 (log2 of the count, capped at 6)
 - offspring the same size as the parent (median body size within 0.5-2x)
 - offspring alike (low spread of body sizes)
 - room left over (no world-filling lattice or flood)"""
import numpy as np, pickle, sys, time
from multiprocessing import Pool
from lenia import *

HOR = 3000; SNAP = (300, 1500, 3000)


def evaluate(args):
    G, A0 = args
    p = decode(G)
    A = A0.copy(); snaps = {}; t = 0
    for t1 in SNAP:
        A, st, _ = rollout_p(p, A, t1 - t); t = t1; snaps[t1] = A.copy()
    out = []
    for i in range(len(G)):
        par = body_sizes(snaps[300][i].sum(0))
        parent = float(np.median(par)) if len(par) else 0
        sz = body_sizes(A[i].sum(0)); n_mid = len(body_sizes(snaps[1500][i].sum(0)))
        cover = float((A[i].max(0) > 0.1).mean()); n = len(sz)
        if n == 0 or parent == 0 or st['mass'][i] < 5:
            f, why = 0.0, 'died'
        else:
            ratio = float(np.median(sz)) / parent
            cv = float(sz.std() / (sz.mean() + 1e-9))
            size_ok = 1.0 if 0.5 <= ratio <= 2 else 0.3
            room = 1.0 if cover < 0.6 else 0.2
            f = min(np.log2(n), 6) * size_ok * max(0.0, 1 - cv) * room
            why = f'n={n_mid}->{n} ratio={ratio:.2f} cv={cv:.2f} cover={cover:.2f}'
        out.append(dict(fit=float(f), n=n, n_mid=n_mid, why=why, cover=cover,
                        A=(A[i] * 255).astype(np.uint8), A300=(snaps[300][i] * 255).astype(np.uint8)))
    return out


if __name__ == '__main__':
    budget = float(sys.argv[1]); rng = np.random.default_rng(21)
    pop0 = pickle.load(open('illum.pkl', 'rb'))['pop']; V = pickle.load(open('verify.pkl', 'rb'))
    E = pickle.load(open('elites_frozen.pkl', 'rb')); D = pickle.load(open('divcheck.pkl', 'rb'))
    seeds = []
    for i in (168, 294, 126, 129, 169, 276, 21, 41, 286):
        A = V['final'][V['ids'].index(i)] if i in V['ids'] else pop0[i]['A'].astype(np.float32) / 255
        seeds.append((pop0[i]['g'], np.clip(A, 0, 1), f'zoo{i}'))
    seeds.append((E[(1, 2)]['g'], E[(1, 2)]['A'].astype(np.float32) / 255, 'E12'))
    for k, d in enumerate(D):
        seeds.append((d['g'], d['snaps'][4000].astype(np.float32) / 255, f'div{k}'))
    P = []
    for g, A, src in seeds:
        P.append(dict(g=g, body=isolate(A.astype(np.float32)), src=src))
    pool = Pool(2); t0 = time.time()
    def run(batch):
        G = np.array([b['g'] for b in batch]); A0 = np.array([b['body'] for b in batch])
        h = (len(batch) + 1) // 2
        res = sum(pool.map(evaluate, [(G[:h], A0[:h]), (G[h:], A0[h:])]), [])
        for b, r in zip(batch, res): b.update(r)
    run(P)
    for b in sorted(P, key=lambda b: -b['fit']): print('seed', b['src'], round(b['fit'], 2), b['why'], flush=True)
    hist = []; found = []
    gen = 0
    while time.time() - t0 < budget:
        gen += 1
        P.sort(key=lambda b: -b['fit']); par = P[:8]
        kids = []
        for k in range(16):
            a = par[rng.integers(0, len(par))]
            g = a['g'].copy(); m = np.zeros(GLEN, bool); m[:K * NK] = rng.random(K * NK) < 0.2
            g = np.clip(g + m * rng.normal(0, rng.choice([0.03, 0.06]), GLEN), 0, 1)
            # the child starts from the parent's own body, isolated again
            kids.append(dict(g=g, body=isolate(a['A300'].astype(np.float32) / 255) if a['fit'] > 0 else a['body'], src=a['src']))
        run(kids)
        found += [k for k in kids if k['fit'] >= 3]
        P = sorted(P[:8] + kids, key=lambda b: -b['fit'])[:12]
        hist.append((gen, round(P[0]['fit'], 2), P[0]['why'], P[0]['src'], len(found), round(time.time() - t0)))
        print(*hist[-1], flush=True)
        pickle.dump(dict(P=P, found=found, hist=hist), open('replic.pkl', 'wb'))
