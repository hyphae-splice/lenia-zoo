"""Batched multi-channel Lenia (numpy/scipy FFT).

Genome (per simulation), all in [0,1] before decoding:
  per kernel k (K = C*C, one per source->target pair):
     mu, sigma, h, r, b0, b1, b2          -> 7 numbers
  global: R, init density, init patch size, init smoothness  -> 4 numbers
plus an integer init seed.
"""
import numpy as np
from scipy import fft as sfft

C = 3
K = C * C
SRC = np.repeat(np.arange(C), C)   # kernel k reads channel SRC[k]
DST = np.tile(np.arange(C), C)     # ... and writes channel DST[k]
NK = 7
GLEN = K * NK + 4
N = 128
T = 10.0


def decode(g):
    """g: [B, GLEN] in [0,1] -> dict of physical params."""
    g = np.clip(g, 0, 1)
    k = g[:, :K * NK].reshape(-1, K, NK)
    p = {}
    p['mu'] = 0.05 + 0.45 * k[..., 0]
    p['sigma'] = 0.005 + 0.115 * k[..., 1] ** 1.5
    h = 0.02 + k[..., 2]
    # zero out weak kernels so that sparse couplings are reachable
    h = np.where(k[..., 2] < 0.15, 0.0, h)
    # normalise incoming weights per target channel
    tot = np.zeros((g.shape[0], C))
    for c in range(C):
        tot[:, c] = h[:, DST == c].sum(1)
    tot = np.where(tot == 0, 1, tot)
    p['h'] = h / tot[:, DST]
    p['r'] = 0.35 + 0.65 * k[..., 3]
    b = k[..., 4:7].copy()
    b[..., 0] = 1.0                       # first ring always on
    b[..., 1] = np.where(b[..., 1] < 0.4, 0, b[..., 1])
    b[..., 2] = np.where(b[..., 2] < 0.6, 0, b[..., 2])
    b[..., 1] = np.where((b[..., 2] > 0) & (b[..., 1] == 0), 1e-3, b[..., 1])
    p['b'] = b
    gl = g[:, K * NK:]
    p['R'] = 8 + 8 * gl[:, 0]
    p['dens'] = 0.25 + 0.75 * gl[:, 1]
    p['patch'] = (20 + 44 * gl[:, 2]).astype(int)
    p['smooth'] = 1 + 5 * gl[:, 3]
    return p


def kernels_fft(p, n=N):
    B = p['mu'].shape[0]
    y, x = np.mgrid[-n // 2:n // 2, -n // 2:n // 2]
    d = np.sqrt(x * x + y * y)[None, None]                 # [1,1,n,n]
    dn = d / (p['R'][:, None, None, None] * p['r'][:, :, None, None])
    nring = (p['b'] > 0).sum(-1)[:, :, None, None]          # [B,K,1,1]
    br = dn * nring
    idx = np.minimum(br.astype(int), 2)
    beta = np.take_along_axis(p['b'][:, :, :, None, None].repeat(n, 3).repeat(n, 4),
                              idx[:, :, None], axis=2)[:, :, 0]
    core = np.exp(-((br % 1 - 0.5) / 0.15) ** 2 / 2)
    Kr = (dn < 1) * beta * core
    Kr = Kr / Kr.sum((-1, -2), keepdims=True)
    Kr = np.fft.ifftshift(Kr, axes=(-1, -2))
    return sfft.rfft2(Kr.astype(np.float32), workers=2)


def init_state(p, seeds, n=N):
    B = len(seeds)
    A = np.zeros((B, C, n, n), np.float32)
    for i, s in enumerate(seeds):
        rng = np.random.default_rng(int(s))
        m = int(p['patch'][i])
        lo = max(2, int(round(m / p['smooth'][i])))
        z = rng.random((C, lo, lo))
        # bilinear upsample of low-res noise -> blobby patch
        xi = np.linspace(0, lo - 1, m)
        i0 = np.floor(xi).astype(int); i1 = np.minimum(i0 + 1, lo - 1); f = xi - i0
        z = z[:, i0] * (1 - f)[None, :, None] + z[:, i1] * f[None, :, None]
        z = z[:, :, i0] * (1 - f)[None, None] + z[:, :, i1] * f[None, None]
        yy, xx = np.mgrid[0:m, 0:m]
        mask = (((yy - m / 2 + .5) ** 2 + (xx - m / 2 + .5) ** 2) < (m / 2) ** 2)
        o = (n - m) // 2
        A[i, :, o:o + m, o:o + m] = z * mask * p['dens'][i]
    return A


def make_step(p, Kf):
    mu = p['mu'][:, :, None, None].astype(np.float32)
    sg = p['sigma'][:, :, None, None].astype(np.float32)
    h = p['h'][:, :, None, None].astype(np.float32)

    def step(A):
        Af = sfft.rfft2(A, workers=2)
        U = sfft.irfft2(Af[:, SRC] * Kf, s=A.shape[-2:], workers=2)
        G = (2 * np.exp(-((U - mu) / sg) ** 2 / 2) - 1) * h
        D = np.zeros_like(A)
        for c in range(C):
            D[:, c] = G[:, DST == c].sum(1)
        return np.clip(A + D / T, 0, 1)
    return step


def centroid(A):
    """circular centre of mass on the torus, [B,2] in pixels."""
    n = A.shape[-1]
    m = A.sum(1)
    ang = 2 * np.pi * np.arange(n) / n
    out = []
    for ax in (1, 2):
        w = m.sum(3 - ax)
        out.append((np.arctan2((w * np.sin(ang)).sum(1), (w * np.cos(ang)).sum(1)) % (2 * np.pi)) * n / (2 * np.pi))
    return np.stack(out, 1)


def recentre(A):
    c = centroid(A)
    n = A.shape[-1]
    return np.stack([np.roll(a, (int(round(n / 2 - cy)), int(round(n / 2 - cx))), (1, 2))
                     for a, (cy, cx) in zip(A, c)])


def rollout(g, seeds, steps=300, snaps=(), A0=None):
    """returns final state, stats dict, and snapshots {t: state}."""
    p = decode(g)
    A = init_state(p, seeds) if A0 is None else A0.copy()
    return rollout_p(p, A, steps, snaps)


def rollout_p(p, A, steps=300, snaps=()):
    """same as rollout but from physical params and an explicit state."""
    A = A.copy()
    Kf = kernels_fft(p, A.shape[-1])
    step = make_step(p, Kf)
    n = A.shape[-1]
    out = {}
    path = 0.0; prev_c = None; act = 0.0; masses = []; disp = np.zeros((len(A), 2))
    for t in range(1, steps + 1):
        A2 = step(A)
        if t > steps // 2:
            act = act + np.abs(A2 - A).mean((1, 2, 3))
            if t % 5 == 0:
                c = centroid(A2)
                if prev_c is not None:
                    dlt = (c - prev_c + n / 2) % n - n / 2
                    disp += dlt
                    path = path + np.hypot(*dlt.T)
                prev_c = c
                masses.append(A2.sum((1, 2, 3)))
        A = A2
        if t in snaps:
            out[t] = A.copy()
    masses = np.array(masses)
    half = steps - steps // 2
    st = dict(mass=masses[-1],
              mass_cv=masses.std(0) / (masses.mean(0) + 1e-9),
              mass_drift=(masses[-1] - masses[0]) / (masses.mean(0) + 1e-9),
              area=(A.max(1) > 0.1).mean((1, 2)),
              extent=extent(A),
              activity=act / half * T,
              speed=np.hypot(*disp.T) / half * T,         # net px per time unit
              wander=path / half * T)
    return A, st, out


def extent(A):
    """fraction of 8x8 coarse blocks containing anything"""
    n = A.shape[-1]
    m = A.max(1).reshape(len(A), n // 8, 8, n // 8, 8).max((2, 4))
    return (m > 0.1).mean((1, 2))


def viable(st, lo=0.004, hi=0.30):
    return ((st['extent'] < 0.3) & (st['area'] > lo) & (st['area'] < hi) & (st['mass_cv'] < 0.25)
            & (np.abs(st['mass_drift']) < 0.3) & np.isfinite(st['mass']))


def render(A):
    """[C,n,n] -> uint8 RGB"""
    return (np.clip(A.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)


def count_bodies(T, thr=0.15, min_px=8):
    """connected bodies on the torus (labels merged across the wrap), ignoring specks."""
    from scipy import ndimage
    m = T > thr
    lab, n = ndimage.label(m)
    if n == 0: return 0
    par = list(range(n + 1))
    def f(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for a, b in list(zip(lab[0], lab[-1])) + list(zip(lab[:, 0], lab[:, -1])):
        if a and b: par[f(a)] = f(b)
    sizes = {}
    for l, s in zip(range(1, n + 1), ndimage.sum(np.ones_like(T), lab, range(1, n + 1))):
        r = f(l); sizes[r] = sizes.get(r, 0) + s
    return sum(1 for s in sizes.values() if s >= min_px)


def main_body_share(T, thr=0.15):
    """fraction of total mass in the largest torus-connected body"""
    from scipy import ndimage
    m = T > thr
    lab, n = ndimage.label(m)
    if n == 0: return 0.0
    par = list(range(n + 1))
    def f(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for a, b in list(zip(lab[0], lab[-1])) + list(zip(lab[:, 0], lab[:, -1])):
        if a and b: par[f(a)] = f(b)
    ms = {}
    for l, s in zip(range(1, n + 1), ndimage.sum(T, lab, range(1, n + 1))):
        r = f(l); ms[r] = ms.get(r, 0) + s
    return max(ms.values()) / (T.sum() + 1e-9)


def torus_labels(T, thr=0.15):
    """labels of connected bodies on the torus (merged across the wrap) -> (lab array, list of root ids)"""
    from scipy import ndimage
    lab, n = ndimage.label(T > thr)
    par = np.arange(n + 1)
    def f(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for a, b in list(zip(lab[0], lab[-1])) + list(zip(lab[:, 0], lab[:, -1])):
        if a and b: par[f(a)] = f(b)
    roots = np.array([f(i) for i in range(n + 1)])
    return roots[lab], sorted(set(roots[1:].tolist()))


def body_sizes(T, thr=0.15, min_px=8):
    lab, roots = torus_labels(T, thr)
    s = np.bincount(lab.ravel(), minlength=lab.max() + 1)
    return np.array([s[r] for r in roots if s[r] >= min_px])


def isolate(A, m=64):
    """keep only the largest body (plus a 3-cell margin), centred in an empty world of the same size"""
    from scipy import ndimage
    T = A.sum(0); lab, roots = torus_labels(T)
    if not roots: return A * 0
    s = np.bincount(lab.ravel()); big = max(roots, key=lambda r: s[r])
    mask = lab == big
    n = A.shape[-1]
    mask = ndimage.binary_dilation(np.pad(mask, 4, mode='wrap'), iterations=3)[4:-4, 4:-4]
    B = A * mask[None]
    cy, cx = centroid(B[None])[0]
    return np.roll(B, (int(round(n / 2 - cy)), int(round(n / 2 - cx))), (1, 2)).astype(np.float32)
