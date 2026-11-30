"""Shared world for several species. Species s keeps its own three fields A_s and
its own kernels. It senses M_s = (1-lam)*A_s + lam*sum_all(A): lam=0 means species
pass through each other like ghosts, lam=1 means each treats all matter as its own.
Total matter per channel is capped at 1 (crowding)."""
import numpy as np
from scipy import fft as sfft
from lenia import kernels_fft, SRC, DST, C, K, T, centroid


def stack_p(ps):
    return {key: np.concatenate([p[key] for p in ps], 0) for key in ('mu', 'sigma', 'h', 'r', 'b', 'R')}


class Reef:
    def __init__(self, ps, A, lam=0.5):
        """ps: list of single-species physical param dicts (batch 1); A: [S,C,n,n]"""
        self.p = stack_p(ps); self.A = A.astype(np.float32).copy()
        self.lam = np.broadcast_to(np.asarray(lam, np.float32), (len(ps),)).reshape(-1, 1, 1, 1).copy()
        self.Kf = kernels_fft(self.p, A.shape[-1])
        self.mu = self.p['mu'][:, :, None, None].astype(np.float32)
        self.sg = self.p['sigma'][:, :, None, None].astype(np.float32)
        self.h = self.p['h'][:, :, None, None].astype(np.float32)
        self.t = 0

    def step(self):
        A = self.A
        M = (1 - self.lam) * A + self.lam * A.sum(0, keepdims=True)
        Mf = sfft.rfft2(M, workers=2)
        U = sfft.irfft2(Mf[:, SRC] * self.Kf, s=A.shape[-2:], workers=2)
        G = (2 * np.exp(-((U - self.mu) / self.sg) ** 2 / 2) - 1) * self.h
        D = np.zeros_like(A)
        for c in range(C):
            D[:, c] = G[:, DST == c].sum(1)
        A = np.clip(A + D / T, 0, 1)
        tot = A.sum(0, keepdims=True)
        A = np.where(tot > 1, A / np.maximum(tot, 1e-9), A)
        self.A = A.astype(np.float32); self.t += 1

    def run(self, n):
        for _ in range(n): self.step()
        return self


def place(n, items):
    """items: list of (state[C,m,m] float, cy, cx, rot90) -> field [C,n,n] with wraparound"""
    F = np.zeros((C, n, n), np.float32)
    for S, cy, cx, rot in items:
        S = np.rot90(S, rot, axes=(1, 2))
        m = S.shape[-1]
        yy = (np.arange(m) - m // 2 + int(round(cy))) % n
        xx = (np.arange(m) - m // 2 + int(round(cx))) % n
        F[:, yy[:, None], xx[None, :]] = np.maximum(F[:, yy[:, None], xx[None, :]], S)
    return F


def crop_body(A, m=64):
    """recentre a single-species state on its centre of mass and crop m x m"""
    n = A.shape[-1]
    cy, cx = centroid(A[None])[0]
    A = np.roll(A, (int(round(n / 2 - cy)), int(round(n / 2 - cx))), (1, 2))
    o = (n - m) // 2
    return A[:, o:o + m, o:o + m].copy()
