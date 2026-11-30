// Multi-species Lenia on a 128x128 torus. Runs inside a Web Worker (or Node for tests).
// Species s has its own three fields A[s][c] and its own kernels. It senses
// M_s = (1-lam)*A_s + lam*sum_all(A). Total matter per channel is capped at 1.
const N = 128, NN = N * N, DT = 0.1;
const COS = new Float64Array(N / 2), SIN = new Float64Array(N / 2), REV = new Uint16Array(N);
for (let i = 0; i < N / 2; i++) { COS[i] = Math.cos(2 * Math.PI * i / N); SIN[i] = Math.sin(2 * Math.PI * i / N); }
for (let i = 0; i < N; i++) { let r = 0; for (let b = 0; b < 7; b++) if (i & (1 << b)) r |= 1 << (6 - b); REV[i] = r; }
const NEG = new Uint32Array(NN);              // index of -k for each k
for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) NEG[y * N + x] = ((N - y) % N) * N + (N - x) % N;
const tr = new Float64Array(N), ti = new Float64Array(N);
function fft1(re, im, off, stride, inv) {
  for (let i = 0; i < N; i++) { const j = off + i * stride; tr[REV[i]] = re[j]; ti[REV[i]] = im[j]; }
  for (let len = 2; len <= N; len <<= 1) {
    const half = len >> 1, st = N / len;
    for (let s = 0; s < N; s += len) for (let k = 0; k < half; k++) {
      const c = COS[k * st], sn = inv ? SIN[k * st] : -SIN[k * st];
      const a = s + k, b = a + half;
      const xr = tr[b] * c - ti[b] * sn, xi = tr[b] * sn + ti[b] * c;
      tr[b] = tr[a] - xr; ti[b] = ti[a] - xi; tr[a] += xr; ti[a] += xi;
    }
  }
  for (let i = 0; i < N; i++) { const j = off + i * stride; re[j] = tr[i]; im[j] = ti[i]; }
}
function fft2(re, im, inv) {
  for (let y = 0; y < N; y++) fft1(re, im, y * N, 1, inv);
  for (let x = 0; x < N; x++) fft1(re, im, x, N, inv);
  if (inv) { const s = 1 / NN; for (let i = 0; i < NN; i++) { re[i] *= s; im[i] *= s; } }
}
// spectra of two real arrays with one complex FFT
const zr = new Float64Array(NN), zi = new Float64Array(NN);
function fftPair(a, b, Ar, Ai, Br, Bi) {
  zr.set(a); if (b) zi.set(b); else zi.fill(0);
  fft2(zr, zi, false);
  for (let k = 0; k < NN; k++) {
    const m = NEG[k], pr = zr[k], pi = zi[k], qr = zr[m], qi = zi[m];
    Ar[k] = (pr + qr) / 2; Ai[k] = (pi - qi) / 2;
    if (Br) { Br[k] = (pi + qi) / 2; Bi[k] = -(pr - qr) / 2; }
  }
}
function kernelSpectrum(R, k) {
  const re = new Float64Array(NN), im = new Float64Array(NN);
  const nring = k.b.filter(v => v > 0).length; let sum = 0;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const dy = y < N / 2 ? y : y - N, dx = x < N / 2 ? x : x - N;
    const dn = Math.hypot(dx, dy) / (R * k.r);
    if (dn >= 1) continue;
    const br = dn * nring, f = (br % 1) - 0.5;
    const v = k.b[Math.min(Math.floor(br), 2)] * Math.exp(-(f / 0.15) * (f / 0.15) / 2);
    re[y * N + x] = v; sum += v;
  }
  for (let i = 0; i < NN; i++) re[i] /= sum;
  fft2(re, im, false);
  return { re, im };
}

function makeReef(specs, lam) {
  // specs: [{R, kernels:[{src,dst,mu,sigma,h,r,b}]}]
  const S = specs.length;
  const sp = specs.map(s => ({ ks: s.kernels.map(k => Object.assign({ F: kernelSpectrum(s.R, k) }, k)) }));
  const A = specs.map(() => [0, 1, 2].map(() => new Float64Array(NN)));
  const Fr = specs.map(() => [0, 1, 2].map(() => new Float64Array(NN)));
  const Fi = specs.map(() => [0, 1, 2].map(() => new Float64Array(NN)));
  const Tr = [0, 1, 2].map(() => new Float64Array(NN)), Ti = [0, 1, 2].map(() => new Float64Array(NN));
  const Mr = [0, 1, 2].map(() => new Float64Array(NN)), Mi = [0, 1, 2].map(() => new Float64Array(NN));
  const D = specs.map(() => [0, 1, 2].map(() => new Float64Array(NN)));
  const ur = new Float64Array(NN), ui = new Float64Array(NN);
  const world = { A, S, lam, t: 0 };

  function growth(d, u, k) {
    const mu = k.mu, s2 = 2 * k.sigma * k.sigma, h = k.h;
    for (let i = 0; i < NN; i++) { const z = u[i] - mu; d[i] += h * (2 * Math.exp(-z * z / s2) - 1); }
  }
  world.step = function () {
    // forward spectra of every real field, two at a time
    const flat = [];
    for (let s = 0; s < S; s++) for (let c = 0; c < 3; c++) flat.push([s, c]);
    for (let j = 0; j < flat.length; j += 2) {
      const [s1, c1] = flat[j], b = flat[j + 1];
      fftPair(A[s1][c1], b ? A[b[0]][b[1]] : null, Fr[s1][c1], Fi[s1][c1], b ? Fr[b[0]][b[1]] : null, b ? Fi[b[0]][b[1]] : null);
    }
    if (S > 1) for (let c = 0; c < 3; c++) {
      Tr[c].fill(0); Ti[c].fill(0);
      for (let s = 0; s < S; s++) { const a = Fr[s][c], b = Fi[s][c], x = Tr[c], y = Ti[c]; for (let i = 0; i < NN; i++) { x[i] += a[i]; y[i] += b[i]; } }
    }
    for (let s = 0; s < S; s++) {
      const lam = Array.isArray(world.lam) ? (world.lam[s] || 0) : world.lam;
      let XR = Fr[s], XI = Fi[s];
      if (S > 1 && lam > 0) {
        for (let c = 0; c < 3; c++) { const a = Fr[s][c], b = Fi[s][c], x = Tr[c], y = Ti[c], mr = Mr[c], mi = Mi[c];
          for (let i = 0; i < NN; i++) { mr[i] = (1 - lam) * a[i] + lam * x[i]; mi[i] = (1 - lam) * b[i] + lam * y[i]; } }
        XR = Mr; XI = Mi;
      }
      for (let c = 0; c < 3; c++) D[s][c].fill(0);
      const ks = sp[s].ks;
      for (let j = 0; j < ks.length; j += 2) {
        const k1 = ks[j], k2 = ks[j + 1];
        const ar = XR[k1.src], ai = XI[k1.src], kr = k1.F.re, ki = k1.F.im;
        if (k2) {
          const br = XR[k2.src], bi = XI[k2.src], qr = k2.F.re, qi = k2.F.im;
          for (let i = 0; i < NN; i++) {
            const pr = ar[i] * kr[i] - ai[i] * ki[i], pi = ar[i] * ki[i] + ai[i] * kr[i];
            const sr = br[i] * qr[i] - bi[i] * qi[i], si = br[i] * qi[i] + bi[i] * qr[i];
            ur[i] = pr - si; ui[i] = pi + sr;          // P + iQ: real part -> u1, imag -> u2
          }
          fft2(ur, ui, true);
          growth(D[s][k1.dst], ur, k1); growth(D[s][k2.dst], ui, k2);
        } else {
          for (let i = 0; i < NN; i++) { ur[i] = ar[i] * kr[i] - ai[i] * ki[i]; ui[i] = ar[i] * ki[i] + ai[i] * kr[i]; }
          fft2(ur, ui, true);
          growth(D[s][k1.dst], ur, k1);
        }
      }
    }
    for (let s = 0; s < S; s++) for (let c = 0; c < 3; c++) {
      const a = A[s][c], d = D[s][c];
      for (let i = 0; i < NN; i++) { const v = a[i] + DT * d[i]; a[i] = v < 0 ? 0 : v > 1 ? 1 : v; }
    }
    if (S > 1) for (let c = 0; c < 3; c++) for (let i = 0; i < NN; i++) {
      let t = 0; for (let s = 0; s < S; s++) t += A[s][c][i];
      if (t > 1) for (let s = 0; s < S; s++) A[s][c][i] /= t;
    }
    world.t++;
  };
  world.mass = function (s) { let m = 0; for (let c = 0; c < 3; c++) { const a = A[s][c]; for (let i = 0; i < NN; i++) m += a[i]; } return m; };
  return world;
}
if (typeof module !== 'undefined') module.exports = { makeReef, N, NN };
