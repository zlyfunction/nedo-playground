// Live mode driven by NeDO itself on WebGPU (nedo-gpu.js), with a decoupled async GPU pump
// matching the official NeDO WebGPU demo:
//   * pipelined submits (depth <= 2 via onSubmittedWorkDone) targeting ~9 ms GPU chunks
//   * split-step iteration budgeting so even slow/mobile GPUs stay 60/120fps responsive
//   * zero per-frame CPU position readback when paired with nedo-render.js (only reads once on click to pick)
//   * smooth Gaussian grab spring with snag cap & penetration-free multi-body start

import { NedoGPU, loadPack } from './nedo-gpu.js';

const PULL_SPEED_CLOTH = 2.6; // [m/s] smooth & responsive for cloth folding
const PULL_SPEED_TET = 3.2;   // [m/s] snappy for flinging squishy toys & jelly letters

let devicePromise = null;
let weightsPromise = null;

/** The shared GPUDevice (with shader-f16 when available), or null if WebGPU is unavailable. */
export function gpuDevice() {
  if (!devicePromise) {
    devicePromise = (async () => {
      if (!navigator.gpu) return null;
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) return null;
      const hasF16 = adapter.features.has('shader-f16');
      const device = await adapter.requestDevice({
        label: 'nedo_shared_device',
        requiredFeatures: hasF16 ? ['shader-f16'] : [],
      });
      const info = adapter.info ?? {};
      device.label = info.description || [info.vendor, info.architecture].filter(Boolean).join(' ') || 'WebGPU';
      device.hasF16 = hasF16;
      device.addEventListener('uncapturederror', (e) => {
        console.error('[NeDO WebGPU Error]', e.error?.message ?? e);
      });
      return device;
    })().catch((err) => { console.warn('WebGPU unavailable:', err); return null; });
  }
  return devicePromise;
}

/**
 * Separate any slightly overlapping distinct components (e.g., from int16 quantization in baked
 * frames.bin.gz) so DAT never starts with a trapped/snagged vertex between touching solids.
 */
function separateComponents(x, comp, numSurface, numTotal) {
  if (!comp) return;
  const comps = new Map();
  for (let i = 0; i < numSurface; i++) {
    const c = comp[i];
    let info = comps.get(c);
    if (!info) {
      info = { lo: [Infinity, Infinity, Infinity], hi: [-Infinity, -Infinity, -Infinity], verts: [], cx: 0, cy: 0, cz: 0 };
      comps.set(c, info);
    }
    const px = x[3 * i], py = x[3 * i + 1], pz = x[3 * i + 2];
    if (px < info.lo[0]) info.lo[0] = px; if (px > info.hi[0]) info.hi[0] = px;
    if (py < info.lo[1]) info.lo[1] = py; if (py > info.hi[1]) info.hi[1] = py;
    if (pz < info.lo[2]) info.lo[2] = pz; if (pz > info.hi[2]) info.hi[2] = pz;
    info.cx += px; info.cy += py; info.cz += pz;
    info.verts.push(i);
  }
  if (comps.size < 2) return;
  const list = [...comps.entries()].map(([id, info]) => {
    const n = info.verts.length;
    info.cx /= n; info.cy /= n; info.cz /= n;
    return [id, info];
  });
  const shift = new Map();
  for (const [id] of list) shift.set(id, [0, 0, 0]);

  const margin = 0.005;
  for (let a = 0; a < list.length; a++) {
    const [idA, A] = list[a];
    for (let b = a + 1; b < list.length; b++) {
      const [idB, B] = list[b];
      if (A.hi[0] + margin < B.lo[0] || B.hi[0] + margin < A.lo[0] ||
          A.hi[1] + margin < B.lo[1] || B.hi[1] + margin < A.lo[1] ||
          A.hi[2] + margin < B.lo[2] || B.hi[2] + margin < A.lo[2]) continue;
      // Check minimum surface vertex distance between A and B
      let minD2 = Infinity;
      for (let ia = 0; ia < A.verts.length; ia++) {
        const va = A.verts[ia] * 3;
        const ax = x[va], ay = x[va + 1], az = x[va + 2];
        if (ax < B.lo[0] - margin || ax > B.hi[0] + margin ||
            ay < B.lo[1] - margin || ay > B.hi[1] + margin ||
            az < B.lo[2] - margin || az > B.hi[2] + margin) continue;
        for (let ib = 0; ib < B.verts.length; ib++) {
          const vb = B.verts[ib] * 3;
          const dx = ax - x[vb], dy = ay - x[vb + 1], dz = az - x[vb + 2];
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < minD2) minD2 = d2;
        }
      }
      if (minD2 < margin * margin) {
        let dx = B.cx - A.cx, dz = B.cz - A.cz;
        const l = Math.hypot(dx, dz) || 1;
        dx /= l; dz /= l;
        const push = 0.5 * (margin - Math.sqrt(minD2) + 0.003);
        shift.get(idA)[0] -= dx * push; shift.get(idA)[2] -= dz * push;
        shift.get(idB)[0] += dx * push; shift.get(idB)[2] += dz * push;
      }
    }
  }
  for (let i = 0; i < numTotal; i++) {
    const s = shift.get(comp[i]);
    if (s) { x[3 * i] += s[0]; x[3 * i + 2] += s[2]; }
  }
}

export class LiveNeDO {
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
    this.zeroCopy = !!o.zeroCopy;
    this.onFrame = o.onFrame ?? null;
    this.x = new Float32Array(this.n * 3);
    this.time = 0;
    this.grab = null;
    this.generation = 0;
    this.shownSteps = 0;
    this.iterMs = 0;
    this.stepMs = null;
    this.iterBudget = 5;
    this.rate = 1;
    this.stats = null;
    this.lost = false;
    this.iterations = sim.iterations;
    this.damping = 0;
    this.running = false;
    this.paused = false;
    this.pumping = false;
    this.device.lost?.then(() => { this.lost = true; this.running = false; });
  }

  get hasF16() { return this.sim.useF16; }

  setIterations(k) {
    this.iterations = k;
    this.sim.iterations = k;
    this.stepMs = this.iterMs > 0 ? this.iterMs * k : null;
  }

  setDamping(rate) {
    this.damping = rate;
    this.sim.setDamping(rate);
  }

  /**
   * Initialize simulation state.
   * Pass `pos = null` to start cleanly from exact unquantized float32 rest positions (used by Google Toys!).
   */
  start(pos, vel) {
    const n = this.n, ns = this.numSurface;
    const x = new Float32Array(n * 3);
    const v = new Float32Array(n * 3);
    if (!pos) {
      x.set(this.sim.arrays.rest.subarray(0, n * 3));
    } else if (ns < n && this.interior) {
      this.interior.start(pos, vel);
      x.set(this.interior.x);
      // Prevent int16 quantization overlap between adjacent letters from trapping DAT
      separateComponents(x, this.comp, ns, n);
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
      if (vel) v.set(vel.subarray(0, n * 3));
    }
    this.x.set(x);
    this.sim.setState(x, v);
    this.generation++;
    this.shownSteps = 0;
    this.sim.iterations = this.iterations;
    this.sim.setDamping(this.damping);
    this.grab = null;
    this.time = 0;
    this.onFrame?.();
  }

  /** Start the decoupled async GPU simulation pump (matches zhoujingyu.com/nedo/). */
  startPump() {
    this.running = true;
    this.paused = false;
    if (!this.pumping) this.#pump();
  }

  setPaused(p) {
    this.paused = p;
    if (!p && this.running && !this.pumping) this.#pump();
  }

  stopPump() {
    this.running = false;
    this.paused = false;
  }

  async #pump() {
    if (this.pumping || this.lost) return;
    this.pumping = true;
    const canRun = () => this.running && !this.paused && !this.lost && !document.hidden;

    let prevWork = null;
    let prevMeta = null;
    let lastDoneWall = performance.now();
    let clockWall = performance.now();
    let clockSteps = this.sim.steps;
    let clockGen = this.generation;
    let rateWall = performance.now();
    let rateSim = this.time;
    let nextStatsAt = performance.now() + 300;

    const recordTiming = (m) => {
      if (m.gen !== this.generation) return;
      const now = performance.now();
      const dur = Math.max(0.4, now - Math.max(m.t0, lastDoneWall));
      lastDoneWall = now;
      const perIter = dur / Math.max(1, m.iterationsRun);
      this.iterMs = this.iterMs === 0 ? perIter : this.iterMs * 0.8 + perIter * 0.2;
      this.stepMs = this.iterMs * this.iterations;
      // Target ~9ms GPU batches so slow GPUs stay 60fps responsive while fast GPUs fly
      this.iterBudget = Math.max(1, Math.min(20, Math.round(9.0 / Math.max(0.12, this.iterMs))));
      if (now - rateWall > 400) {
        this.rate = (this.time - rateSim) / ((now - rateWall) / 1000);
        rateWall = now;
        rateSim = this.time;
      }
      if (now >= nextStatsAt) {
        nextStatsAt = now + 450;
        this.sim.readStats().then((s) => { if (s) this.stats = s; }).catch(() => {});
      }
    };

    try {
      while (canRun()) {
        const gen = this.generation;
        if (gen !== clockGen) {
          clockWall = performance.now();
          clockSteps = this.sim.steps;
          clockGen = gen;
          rateWall = clockWall;
          rateSim = this.time;
        }
        const dtMs = this.sim.dt * 1000;
        let due = 4;
        if (!this.sim.isMidStep) {
          const now = performance.now();
          due = clockSteps + Math.floor((now - clockWall) / dtMs) - this.sim.steps;
          if (due <= 0) {
            if (prevWork && prevMeta) {
              await prevWork;
              if (!canRun()) break;
              recordTiming(prevMeta);
              prevWork = null;
              prevMeta = null;
            }
            const nextAt = clockWall + (this.sim.steps - clockSteps + 1) * dtMs;
            const waitMs = Math.max(1, Math.min(10, nextAt - performance.now()));
            await new Promise((r) => setTimeout(r, waitMs));
            continue;
          }
          if (due > 24) {
            clockWall = now;
            clockSteps = this.sim.steps;
            due = 4;
          }
        }

        const t0 = performance.now();
        // Smaller batch while dragging for ultra-low pointer latency
        const maxSteps = Math.min(this.grab ? 2 : 4, due);
        const budget = maxSteps === 1 ? Math.min(this.iterBudget, this.sim.remainingIterations) : this.iterBudget;
        const onPos = this.zeroCopy ? null : (x, steps) => {
          if (gen === this.generation && steps > this.shownSteps) { this.shownSteps = steps; this.x.set(x); }
        };
        const { stepsCompleted, iterationsRun } = this.sim.advanceSteps(budget, maxSteps, onPos);
        if (stepsCompleted > 0) {
          this.time = this.sim.time;
          this.onFrame?.();
        }

        const work = this.device.queue.onSubmittedWorkDone();
        const meta = { gen, t0, iterationsRun, stepsCompleted };
        if (prevWork && prevMeta) {
          await prevWork;
          if (!canRun()) { prevWork = null; prevMeta = null; break; }
          recordTiming(prevMeta);
        }
        prevWork = work;
        prevMeta = meta;
      }
      if (prevWork && prevMeta) {
        await prevWork;
        recordTiming(prevMeta);
      }
    } catch (err) {
      console.error('[LiveNeDO pump]', err);
    } finally {
      this.pumping = false;
    }
  }

  /** Legacy rAF step fallback (used only when zeroCopy is false and pump isn't started). */
  step(_elapsed) {
    if (!this.pumping && !this.paused && this.running) this.#pump();
  }

  // ---------------------------------------------------------------------------- picking & pulling
  /** On-demand ray pick (reads GPU positions ONCE on pointerdown -> zero per-frame readback!). */
  async pickFromRay(origin, dir, pickRadius = 0.042) {
    const pos = await this.sim.readPositions();
    if (!pos) return null;
    this.x.set(pos);
    const ns = this.numSurface;
    const r2Max = pickRadius * pickRadius;
    let bestV = -1, bestScore = Infinity, bestDepth = 1.5;
    for (let i = 0; i < ns; i++) {
      const px = pos[3 * i] - origin[0], py = pos[3 * i + 1] - origin[1], pz = pos[3 * i + 2] - origin[2];
      const along = px * dir[0] + py * dir[1] + pz * dir[2];
      if (along <= 0.08) continue;
      const rx = px - along * dir[0], ry = py - along * dir[1], rz = pz - along * dir[2];
      const d2 = rx * rx + ry * ry + rz * rz;
      if (d2 > r2Max) continue;
      const score = d2 * 100 + along * 0.05;
      if (score < bestScore) { bestScore = score; bestV = i; bestDepth = along; }
    }
    if (bestV < 0) return null;
    return {
      vertex: bestV,
      depth: bestDepth,
      point: [pos[3 * bestV], pos[3 * bestV + 1], pos[3 * bestV + 2]],
    };
  }

  /** Grab the mesh at vertex `hit` under world point `point`. */
  grabStart(hit, point) {
    const x = this.x, n = this.n;
    const isTet = this.sim.isTet;
    const sigma = isTet ? (this.meta.live.pullRadius ?? 0.055) : (this.meta.live.pullRadius ?? 0.032);
    const cutR = 3.0 * sigma;
    const cut2 = cutR * cutR;
    const inv2Sig2 = 0.5 / (sigma * sigma);
    const c = this.comp ? this.comp[hit] : -1;
    const hx = x[3 * hit], hy = x[3 * hit + 1], hz = x[3 * hit + 2];
    const ids = [], weights = [], offsets = [];

    for (let i = 0; i < n; i++) {
      if (this.comp && this.comp[i] !== c) continue;
      const dx = x[3 * i] - hx, dy = x[3 * i + 1] - hy, dz = x[3 * i + 2] - hz;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > cut2) continue;
      const w = Math.exp(-d2 * inv2Sig2);
      ids.push(i);
      weights.push(w);
      // Keep grab-time offset for volumetric solids so they lift naturally without violent spin;
      // pinch cloth directly toward pointer target so folds freely rotate 180 deg!
      if (isTet) offsets.push(x[3 * i] - point[0], x[3 * i + 1] - point[1], x[3 * i + 2] - point[2]);
      else offsets.push(0, 0, 0);
    }
    if (!ids.length) {
      ids.push(hit); weights.push(1);
      offsets.push(0, 0, 0);
    }
    const speed = isTet ? PULL_SPEED_TET : PULL_SPEED_CLOTH;
    this.sim.setPull(ids, weights, offsets, point, speed, hit);
    this.grab = { active: true, vertex: hit, ids, weights, offsets, target: point.slice() };
    this.onFrame?.();
    return true;
  }

  grabMove(point) {
    if (!this.grab) return;
    this.grab.target = point.slice();
    this.sim.movePull(point);
    this.onFrame?.();
  }

  grabEnd() {
    if (!this.grab) return;
    this.grab = null;
    this.sim.clearPull();
    this.onFrame?.();
  }

  grabPoint(out) {
    const g = this.grab;
    if (!g) return out;
    out[0] = this.x[3 * g.vertex];
    out[1] = this.x[3 * g.vertex + 1];
    out[2] = this.x[3 * g.vertex + 2];
    return out;
  }

  destroy() {
    this.stopPump();
    this.sim.destroy();
  }
}
