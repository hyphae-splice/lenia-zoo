"""Predator-prey search. A pair = (prey rule, predator rule, prey sensing, predator sensing).
Prey: species that grow or divide. Predators: gliders and drifters.
Fitness rewards both persisting to step 3,000 with oscillating masses, where a rise in
prey is followed later by a rise in predators (lagged correlation of the changes)."""
import numpy as np, pickle, sys, time
from multiprocessing import Pool
from scipy import ndimage
from lenia import *
from reef import Reef, place, crop_body

HOR = 3000; EVERY = 20; BURN = 500


def setup(prey_g, prey_A, pred_g, pred_body):
    """prey keeps its full field; the predator is placed where the prey is thinnest"""
    T = ndimage.uniform_filter(prey_A.sum(0), 24, mode='wrap')
    y, x = np.unravel_index(np.argmin(T), T.shape)
    return np.stack([prey_A, place(N, [(pred_body, y, x, 0)])])


def lagcorr(a, b, lags=range(3, 40)):
    da, db = np.diff(a), np.diff(b)
    best, at = -1.0, 0
    for L in lags:
        x, y = da[:-L], db[L:]
        if x.std() < 1e-9 or y.std() < 1e-9: continue
        c = float(np.corrcoef(x, y)[0, 1])
        if c > best: best, at = c, L
    return best, at


def evaluate(cand):
    A = setup(cand['prey_g'], cand['prey_A'], cand['pred_g'], cand['pred_body'])
    m0 = A.sum((1, 2, 3))
    R = Reef([decode(cand['prey_g'][None]), decode(cand['pred_g'][None])], A, [cand['lp'], cand['lq']])
    series = []; covers = []
    for t in range(HOR):
        R.step()
        if (t + 1) % EVERY == 0:
            series.append(R.A.sum((1, 2, 3))); covers.append(float((R.A.sum(0).max(0) > 0.1).mean()))
            if covers[-1] > 0.5: break                              # flooding: stop early, score 0
    s = np.array(series); s = s[BURN // EVERY:]
    cover = max(covers)
    if len(s) < 20 or cover > 0.5:
        return dict(fit=0.0, alive=False, cvp=0, cvq=0, corr=0, lag=0, cover=cover, peaks=0,
                    series=np.array(series), final=(np.clip(R.A, 0, 1) * 255).astype(np.uint8))
    prey, pred = s[:, 0], s[:, 1]
    alive = prey.min() > 0.05 * m0[0] and pred.min() > 0.05 * m0[1] and prey.max() / (prey.min() + 1e-9) < 5 and pred.max() / (pred.min() + 1e-9) < 5
    from scipy.signal import find_peaks
    tt = np.arange(len(pred))
    dp = prey - np.polyval(np.polyfit(tt, prey, 1), tt); dq = pred - np.polyval(np.polyfit(tt, pred, 1), tt)
    cvp = dp.std() / (prey.mean() + 1e-9); cvq = dq.std() / (pred.mean() + 1e-9)
    peaks = len(find_peaks(dq, prominence=0.1 * pred.mean())[0])
    c, lag = lagcorr(prey, pred)
    f = float(alive) * min(cvp, 0.15) / 0.15 * min(cvq, 0.15) / 0.15 * max(0.0, c) * min(peaks, 4) / 4
    return dict(fit=f, alive=bool(alive), cvp=float(cvp), cvq=float(cvq), corr=c, lag=lag * EVERY, cover=cover, peaks=peaks,
                series=np.array(series), final=(np.clip(R.A, 0, 1) * 255).astype(np.uint8))


if __name__ == '__main__':
    budget = float(sys.argv[1]); rng = np.random.default_rng(32)
    pool_prey = pickle.load(open('pp_prey.pkl', 'rb')); pool_pred = pickle.load(open('pp_pred.pkl', 'rb'))
    def new():
        a = pool_prey[rng.integers(len(pool_prey))]; b = pool_pred[rng.integers(len(pool_pred))]
        return dict(prey=a['key'], pred=b['key'], prey_g=a['g'], prey_A=a['A'], pred_g=b['g'], pred_body=b['body'],
                    lp=float(rng.choice([0.0, 0.25, 0.5])), lq=float(rng.choice([0.5, 0.75, 1.0])))
    pool = Pool(2); t0 = time.time()
    P = [new() for _ in range(32)]
    for c, r in zip(P, pool.map(evaluate, P)): c.update(r)
    hist = []; gen = 0
    while time.time() - t0 < budget:
        gen += 1
        P.sort(key=lambda c: -c['fit']); par = P[:6]
        kids = []
        for k in range(8):
            if rng.random() < 0.25: kids.append(new()); continue
            a = dict(par[rng.integers(len(par))]); r = rng.random()
            if r < 0.4: a['pred_g'] = np.clip(a['pred_g'] + (rng.random(GLEN) < 0.2) * rng.normal(0, 0.04, GLEN), 0, 1)
            elif r < 0.7: a['prey_g'] = np.clip(a['prey_g'] + (rng.random(GLEN) < 0.2) * rng.normal(0, 0.04, GLEN), 0, 1)
            else: a['lp'] = float(np.clip(a['lp'] + rng.normal(0, 0.15), 0, 1)); a['lq'] = float(np.clip(a['lq'] + rng.normal(0, 0.15), 0, 1))
            kids.append(a)
        for c, r in zip(kids, pool.map(evaluate, kids)): c.update(r)
        P = sorted(P[:12] + kids, key=lambda c: -c['fit'])[:16]
        b = P[0]
        hist.append((gen, round(b['fit'], 3), b['prey'], b['pred'], round(b['lp'], 2), round(b['lq'], 2), round(b['corr'], 2), b['lag'], round(b['cvp'], 2), round(b['cvq'], 2), b['peaks'], round(time.time() - t0)))
        print(*hist[-1], flush=True)
        pickle.dump(dict(P=P, hist=hist), open('pp.pkl', 'wb'))
