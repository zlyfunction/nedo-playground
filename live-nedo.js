// Live mode driven by NeDO itself: the WebGPU port in nedo-gpu.js steps the scene with the learned
// optimizer, and a pull of the pointer is an attachment energy that the network minimises with
// everything else. Same interface as LiveSim (live.js), so the page can fall back to the small XPBD
// solver when the browser has no WebGPU.

import { NedoGPU, loadPack } from './nedo-gpu.js';

const PULL_SPEED = 4.0; // fastest motion of the pull target [m/s]: a jump of the pointer does not throw the mesh
// GPU time per submit: under a frame, so the page's own rendering (WebGL, same GPU) is never starved
const BATCH_MS = 12;
const MAX_BATCH = 12; // steps sent to the GPU in one frame at most

let devicePromise = null;
let weightsPromise = null;

/** The shared GPUDevice, or null when the browser cannot run WebGPU compute. */
export function gpuDevice() {
  if (!devicePromise) {
    devicePromise = (async () => {
      if (!navigator.gpu) return null;
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) return null;
      // the network kernels use 32-vertex tiles when 32 KB of workgroup memory is available
      const shared = Math.min(adapter.limits.maxComputeWorkgroupStorageSize, 32768);
      const device = await adapter.requestDevice({ requiredLimits: { maxComputeWorkgroupStorageSize: shared } });
      const info = adapter.info ?? {};
      device.label = info.description || [info.vendor, info.architecture].filter(Boolean).join(' ') || 'WebGPU';
      return device;
    })().catch((err) => { console.warn('WebGPU unavailable:', err); return null; });
  }
  return devicePromise;
}

export class LiveNeDO {
  /**
   * @param o {device, packUrl, weightsUrl, numSurface, comp (Int32Array per vertex: sheet / letter),
   *           interior (optional LiveSim used to place the interior vertices of tet meshes)}
   */
  static async create(o) {
    if (!weightsPromise) weightsPromise = loadPack(o.weightsUrl);
    const [pack, weights] = await Promise.all([loadPack(o.packUrl), weightsPromise]);
    const sim = await NedoGPU.create(o.device, pack, weights);
    return new LiveNeDO(o, sim);
  }

  constructor(o, sim) {
    this.kind = 'nedo';
    this.device = o.device;
    this.sim = sim;
    this.meta = sim.meta;
    this.n = sim.N;
    this.numSurface = o.numSurface;
    this.comp = o.comp;
    this.interior = o.interior ?? null;
    this.x = new Float32Array(this.n * 3);
    this.time = 0;
    this.grab = null;
    this.acc = 0;
    this.inFlight = 0;
    this.stepMs = null;
    this.lastDone = 0;
    this.shownSteps = 0;
    this.generation = 0; // bumped by start(): positions of batches sent before a restart are dropped
    this.rate = 1;
    this.rateClock = { wall: performance.now(), sim: 0 };
    this.stats = null;
    this.lost = false;
    this.iterations = sim.iterations;
    this.damping = 0;
    this.device.lost?.then(() => { this.lost = true; });
  }

  setIterations(k) { this.iterations = k; this.sim.iterations = k; this.stepMs = null; }
  setDamping(rate) { this.damping = rate; this.sim.setDamping(rate); }

  /** pos / vel: the first numSurface vertices, as shown on screen. */
  start(pos, vel) {
    const n = this.n, ns = this.numSurface;
    const x = new Float32Array(n * 3), v = new Float32Array(n * 3);
    if (ns < n && this.interior) {
      // place the interior of the solid letters inside the displayed surface (rigid fit + relaxation)
      this.interior.start(pos, vel);
      x.set(this.interior.x);
      // interior velocity: the mean surface velocity of its letter
      const sum = new Map();
      for (let i = 0; i < ns; i++) {
        const c = this.comp[i];
        const s = sum.get(c) ?? [0, 0, 0, 0];
        s[0] += vel[3 * i]; s[1] += vel[3 * i + 1]; s[2] += vel[3 * i + 2]; s[3]++;
        sum.set(c, s);
      }
      v.set(vel.subarray(0, ns * 3));
      for (let i = ns; i < n; i++) {
        const s = sum.get(this.comp[i]);
        if (s) { v[3 * i] = s[0] / s[3]; v[3 * i + 1] = s[1] / s[3]; v[3 * i + 2] = s[2] / s[3]; }
      }
    } else {
      x.set(pos.subarray(0, n * 3));
      v.set(vel.subarray(0, n * 3));
    }
    this.x.set(x);
    this.sim.setState(x, v);
    this.generation++;
    this.shownSteps = 0;
    this.sim.iterations = this.iterations;
    this.sim.setDamping(this.damping);
    this.grab = null;
    this.time = 0;
    this.acc = 0;
    this.rateClock = { wall: performance.now(), sim: 0 };
  }

  /** Advance by `elapsed` seconds of wall time: send the steps that are due, never wait for the GPU. */
  step(elapsed) {
    if (this.lost) return;
    const dt = this.sim.dt;
    this.acc += elapsed;
    const due = Math.floor(this.acc / dt + 1e-6);
    if (due > 0 && this.inFlight < 2) {
      // keep one submit around a frame of GPU time, so a slow GPU plays in slow motion instead of lagging
      const fit = this.stepMs ? Math.max(1, Math.floor(BATCH_MS / this.stepMs)) : 1;
      const count = Math.min(due, MAX_BATCH, fit);
      const sent = performance.now();
      const gen = this.generation;
      this.sim.step(count, true, (x, steps) => {
        if (gen === this.generation && steps > this.shownSteps) { this.shownSteps = steps; this.x.set(x); }
      });
      this.inFlight++;
      this.device.queue.onSubmittedWorkDone().then(() => {
        this.inFlight--;
        // the GPU started this batch when it was submitted or when the previous one finished
        const done = performance.now(), ms = (done - Math.max(sent, this.lastDone)) / count;
        this.lastDone = done;
        this.stepMs = this.stepMs === null ? ms : 0.8 * this.stepMs + 0.2 * ms;
      });
      this.acc -= count * dt;
      this.time += count * dt;
    }
    this.acc = Math.min(this.acc, 2 * MAX_BATCH * dt); // time the GPU cannot follow is dropped
    const now = performance.now();
    if (now - this.rateClock.wall > 500) {
      this.rate = (this.time - this.rateClock.sim) / ((now - this.rateClock.wall) / 1000);
      this.rateClock = { wall: now, sim: this.time };
      this.sim.readStats().then((s) => { if (s) this.stats = s; }).catch(() => {});
    }
  }

  // ---------------------------------------------------------------------------- the pull
  /** Grab the mesh at vertex `hit` (simulation numbering) under the world point `point`. */
  grabStart(hit, point) {
    const x = this.x, n = this.n, R = this.meta.live.pullRadius ?? 0.05;
    const c = this.comp ? this.comp[hit] : -1;
    const ids = [], weights = [], offsets = [];
    for (let i = 0; i < n; i++) {
      if (this.comp && this.comp[i] !== c) continue;
      const dx = x[3 * i] - point[0], dy = x[3 * i + 1] - point[1], dz = x[3 * i + 2] - point[2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > R * R) continue;
      const u = 1 - d2 / (R * R);
      ids.push(i); weights.push(u * u); offsets.push(dx, dy, dz);
    }
    if (!ids.length) {
      ids.push(hit); weights.push(1);
      offsets.push(x[3 * hit] - point[0], x[3 * hit + 1] - point[1], x[3 * hit + 2] - point[2]);
    }
    this.sim.pullAlpha = this.meta.live.pullAlpha ?? 1.0;
    this.sim.setPull(ids, weights, offsets, point, PULL_SPEED);
    this.grab = { ids, weights, offsets, hit, target: point.slice() }; // target: the pointer (the page draws it)
    return true;
  }

  grabMove(point) {
    if (!this.grab) return;
    this.grab.target = point.slice();
    this.sim.movePull(point);
  }

  grabEnd() {
    if (!this.grab) return;
    this.grab = null;
    this.sim.clearPull();
  }

  /** Where the grabbed patch holds the pointer's point (equals the target when the pull is satisfied). */
  grabPoint(out) {
    const g = this.grab;
    if (!g) return out;
    let w = 0;
    out[0] = out[1] = out[2] = 0;
    g.ids.forEach((i, k) => {
      const wk = g.weights[k], o = g.offsets;
      out[0] += wk * (this.x[3 * i] - o[3 * k]); out[1] += wk * (this.x[3 * i + 1] - o[3 * k + 1]); out[2] += wk * (this.x[3 * i + 2] - o[3 * k + 2]);
      w += wk;
    });
    if (w > 0) { out[0] /= w; out[1] /= w; out[2] /= w; }
    return out;
  }

  destroy() { this.sim.destroy(); }
}
