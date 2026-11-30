// Simulation controller. Works inside a Web Worker (post = self.postMessage) or
// on the main thread as a fallback. Depends on engine.js (makeReef, N, NN).
function createSim(post) {
  let specs = [], world = null, playing = true, speed = 2, lam = 0.5, colour = 'fields';
  let follow = false, waitingAck = false, test = null, timer = null, initial = null;
  const PAL = [[232, 176, 74], [70, 200, 235], [225, 95, 175], [150, 225, 90]];
  let rnd = 12345; const rand = () => (rnd = (rnd * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;

  function build(newSpecs, fields) {
    specs = newSpecs;
    world = makeReef(specs, lam);
    for (let s = 0; s < specs.length; s++) for (let c = 0; c < 3; c++) world.A[s][c].set(fields[s][c]);
  }
  function snapshot() { return world.A.map(f => f.map(a => Float64Array.from(a))); }
  function totals() { const m = []; for (let s = 0; s < world.S; s++) m.push(world.mass(s)); return m; }

  // circular centre of mass of everything, and of the largest connected body
  const COS_T = new Float64Array(N), SIN_T = new Float64Array(N);
  for (let i = 0; i < N; i++) { COS_T[i] = Math.cos(2 * Math.PI * i / N); SIN_T[i] = Math.sin(2 * Math.PI * i / N); }
  const ang = a => ((a % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI) * N / (2 * Math.PI);
  function totalField() {
    const T = new Float64Array(NN);
    for (let s = 0; s < world.S; s++) for (let c = 0; c < 3; c++) { const a = world.A[s][c]; for (let i = 0; i < NN; i++) T[i] += a[i]; }
    return T;
  }
  function centre(T, mask) {
    let sx = 0, cx = 0, sy = 0, cy = 0;
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const i = y * N + x; if (mask && !mask[i]) continue; const m = T[i]; if (!m) continue;
      cx += m * COS_T[x]; sx += m * SIN_T[x]; cy += m * COS_T[y]; sy += m * SIN_T[y];
    }
    return [ang(Math.atan2(sx, cx)), ang(Math.atan2(sy, cy))];
  }
  function largestBody(T) {
    const lab = new Int32Array(NN), q = new Int32Array(NN); let best = 0, bestN = 0, id = 0;
    for (let i0 = 0; i0 < NN; i0++) {
      if (lab[i0] || T[i0] <= 0.15) continue;
      id++; let h = 0, t = 0; q[t++] = i0; lab[i0] = id;
      while (h < t) {
        const i = q[h++], x = i % N, y = (i / N) | 0;
        const nb = [y * N + (x + 1) % N, y * N + (x + N - 1) % N, ((y + 1) % N) * N + x, ((y + N - 1) % N) * N + x];
        for (const j of nb) if (!lab[j] && T[j] > 0.15) { lab[j] = id; q[t++] = j; }
      }
      if (t > bestN) { bestN = t; best = id; }
    }
    if (!best) return null;
    const mask = new Uint8Array(NN); for (let i = 0; i < NN; i++) mask[i] = lab[i] === best;
    const c = centre(T, mask);
    return { x: c[0], y: c[1], r: Math.sqrt(bestN / Math.PI), bodies: id };
  }

  function cut(p) {
    // p: {x, y, shape, size, strength, angle}
    const s = p.size, f = p.strength, R = Math.ceil(s) + 2;
    const ca = Math.cos(p.angle * Math.PI / 180), sa = Math.sin(p.angle * Math.PI / 180);
    for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
      const ox = Math.round(p.x) + dx - p.x, oy = Math.round(p.y) + dy - p.y, d = Math.hypot(ox, oy);
      let hit = false, keep = 1 - f;
      if (p.shape === 'disc') hit = d < s;
      else if (p.shape === 'square') hit = Math.abs(ox) < s && Math.abs(oy) < s;
      else if (p.shape === 'ring') hit = d < s && d > s - 2.5;
      else if (p.shape === 'slash') { const along = ox * ca + oy * sa, across = -ox * sa + oy * ca; hit = Math.abs(along) < s && Math.abs(across) < 1.5; }
      else if (p.shape === 'scatter') { hit = d < s && rand() < f; keep = 0; }
      if (!hit) continue;
      const i = (((Math.round(p.y) + dy) % N + N) % N) * N + (((Math.round(p.x) + dx) % N + N) % N);
      for (let k = 0; k < world.S; k++) for (let c = 0; c < 3; c++) world.A[k][c][i] *= keep;
    }
  }

  function stamp(p) {
    // p: {spec, body (Uint8 m*m*3), m, x, y, rot}. Adds a species to the world if it is new.
    let s = specs.findIndex(q => q.key === p.spec.key);
    if (s < 0) {
      if (specs.length >= 4) { post({ type: 'note', text: 'A world holds at most four species. Clear it or reload to start again.' }); return; }
      const fields = snapshot(); fields.push([0, 1, 2].map(() => new Float64Array(NN)));
      const t0 = world.t; build(specs.concat([p.spec]), fields); world.t = t0; s = specs.length - 1;
      initial = null;
    }
    const m = p.m, cx = Math.round(p.x), cy = Math.round(p.y);
    for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) {
      // np.rot90(S, rot): out[y][x] = in[x][m-1-y] per quarter turn
      let sy = y, sx = x; for (let r = 0; r < p.rot; r++) { const t = sy; sy = sx; sx = m - 1 - t; }
      const src = (sy * m + sx) * 3;
      const i = (((cy + y - (m >> 1)) % N + N) % N) * N + (((cx + x - (m >> 1)) % N + N) % N);
      for (let c = 0; c < 3; c++) world.A[s][c][i] = Math.max(world.A[s][c][i], p.body[src + c] / 255);
    }
  }

  function frame() {
    const rgba = new Uint8ClampedArray(NN * 4); let cover = 0;
    for (let i = 0; i < NN; i++) {
      let r = 0, g = 0, b = 0, any = 0;
      for (let s = 0; s < world.S; s++) {
        const a0 = world.A[s][0][i], a1 = world.A[s][1][i], a2 = world.A[s][2][i];
        if (a0 > 0.1 || a1 > 0.1 || a2 > 0.1) any = 1;
        if (colour === 'species') { const v = Math.min(1, (a0 + a1 + a2) / 1.2), P = PAL[s]; r += P[0] * v; g += P[1] * v; b += P[2] * v; }
        else { r += a0 * 255; g += a1 * 255; b += a2 * 255; }
      }
      const o = i * 4; rgba[o] = r; rgba[o + 1] = g; rgba[o + 2] = b; rgba[o + 3] = 255; cover += any;
    }
    const m = totals();
    let ctr = null;
    if (follow) { const T = totalField(); const lb = largestBody(T); ctr = lb ? [lb.x, lb.y] : null; }
    post({ type: 'frame', t: world.t, rgba, mass: m, cover: cover / NN, S: world.S, keys: specs.map(q => q.key), ctr }, [rgba.buffer]);
  }

  function testStep() {
    if (!test) return;
    if (world.t % 10 === 0) {
      const m = totals(), tot = m.reduce((a, b) => a + b, 0);
      test.series.push(m.map((v, s) => v / (test.pre[s] + 1e-9)));
      test.tot.push(tot / (test.preTot + 1e-9));
    }
    if (world.t - test.t0 >= test.horizon || test.tot[test.tot.length - 1] < 0.005) finishTest();
  }
  function finishTest() {
    const r = test.tot, last = r[r.length - 1], el = world.t - test.t0;
    let cover = 0; const T = totalField(); for (let i = 0; i < NN; i++) cover += T[i] > 0.1; cover /= NN;
    let verdict, cls;
    if (last < 0.02) { verdict = `Died ${el} steps after the wound.`; cls = 'bad'; }
    else if (last > 1.4 || cover > Math.max(0.35, 2 * test.preCover)) { verdict = `Overgrew: mass at ${Math.round(last * 100)}% of before after ${el} steps.`; cls = 'warn'; }
    else if (last >= 0.7) {
      let k = r.length - 1; while (k > 0 && r[k - 1] >= 0.9 && r[k - 1] <= 1.1) k--;
      const back = r.slice(k).every(v => v >= 0.9 && v <= 1.1);
      verdict = back ? `Recovered: back within 10% of its pre-wound mass by step +${k * 10}, and held there.` : `Survived: mass at ${Math.round(last * 100)}% of before after ${el} steps.`;
      cls = 'good';
    } else { verdict = `Shrank: mass at ${Math.round(last * 100)}% of before after ${el} steps.`; cls = 'warn'; }
    post({ type: 'test', done: true, verdict, cls, series: test.series, tot: test.tot, lost: test.lost });
    test = null;
  }
  function startTest(p) {
    const T = totalField(); const lb = largestBody(T);
    if (!lb) { post({ type: 'test', done: true, verdict: 'Nothing to wound: the world is empty.', cls: 'bad', series: [], tot: [] }); return; }
    const pre = totals(), preTot = pre.reduce((a, b) => a + b, 0);
    let preCover = 0; for (let i = 0; i < NN; i++) preCover += T[i] > 0.1; preCover /= NN;
    cut(Object.assign({}, p, { x: lb.x, y: lb.y }));
    const post1 = totals().reduce((a, b) => a + b, 0);
    test = { pre, preTot, preCover, t0: world.t, horizon: p.horizon || 1000, series: [], tot: [], lost: 1 - post1 / preTot };
    post({ type: 'test', done: false, at: [lb.x, lb.y], lost: test.lost });
    playing = true;
  }

  function loop() {
    timer = null;
    if (!world || !playing || waitingAck) return;
    for (let k = 0; k < speed; k++) { world.step(); testStep(); }
    waitingAck = true; frame();
  }
  function kick() { if (!timer) timer = setTimeout(loop, 0); }

  return function onMessage(msg) {
    switch (msg.type) {
      case 'scene':
        lam = msg.lam != null ? msg.lam : lam; test = null;
        build(msg.specs, msg.fields); initial = { specs: msg.specs, fields: snapshot() };
        waitingAck = false; frame(); break;
      case 'restart':
        if (initial) { test = null; build(initial.specs, initial.fields.map(f => f.map(a => Float64Array.from(a)))); waitingAck = false; frame(); }
        break;
      case 'clear':
        test = null; build([], []); initial = null; waitingAck = false; frame(); break;
      case 'ack': waitingAck = false; break;
      case 'play': playing = msg.on; break;
      case 'speed': speed = msg.n; break;
      case 'lam': lam = msg.v; if (world) world.lam = lam; break;
      case 'colour': colour = msg.v; if (world) { waitingAck = false; frame(); } break;
      case 'follow': follow = msg.on; break;
      case 'cut': cut(msg.p); if (!playing) { waitingAck = false; frame(); } break;
      case 'stamp': stamp(msg.p); if (!playing) { waitingAck = false; frame(); } break;
      case 'test': startTest(msg.p); break;
      case 'canceltest': test = null; break;
    }
    kick();
  };
}
if (typeof module !== 'undefined') module.exports = { createSim };
