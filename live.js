// Live mode: a small XPBD solver (Macklin et al. 2016, "small steps" variant) that picks up any
// baked NeDO frame and lets the user drag the cloth or the jelly letters in real time.
// It is an approximate real-time stand-in; the baked playback is the NeDO solve.

const GRAVITY = -9.81;
const MAX_SPEED = 9;

// ------------------------------------------------------------------ helpers
function quatFromRotationFit(A, q, iters = 30) {
    // Müller et al. 2016, "A robust method to extract the rotational part of deformations".
    // A: 9 numbers, column-major (A[3*c + r]); q: [x, y, z, w] in/out.
    for (let it = 0; it < iters; it++) {
        const [x, y, z, w] = q;
        const R = [
            1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w),
            2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w),
            2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y),
        ];
        let ox = 0, oy = 0, oz = 0, den = 0;
        for (let c = 0; c < 3; c++) {
            const r0 = R[3 * c], r1 = R[3 * c + 1], r2 = R[3 * c + 2];
            const a0 = A[3 * c], a1 = A[3 * c + 1], a2 = A[3 * c + 2];
            ox += r1 * a2 - r2 * a1; oy += r2 * a0 - r0 * a2; oz += r0 * a1 - r1 * a0;
            den += r0 * a0 + r1 * a1 + r2 * a2;
        }
        const s = 1 / (Math.abs(den) + 1e-9);
        ox *= s; oy *= s; oz *= s;
        const ang = Math.hypot(ox, oy, oz);
        if (ang < 1e-9) break;
        const h = Math.sin(ang / 2) / ang, dw = Math.cos(ang / 2);
        const dx = ox * h, dy = oy * h, dz = oz * h;
        // q = dq * q
        const nx = dw * x + dx * w + dy * z - dz * y;
        const ny = dw * y - dx * z + dy * w + dz * x;
        const nz = dw * z + dx * y - dy * x + dz * w;
        const nw = dw * w - dx * x - dy * y - dz * z;
        const l = Math.hypot(nx, ny, nz, nw);
        q[0] = nx / l; q[1] = ny / l; q[2] = nz / l; q[3] = nw / l;
    }
    return q;
}

class SpatialHash {
    constructor(spacing, maxItems) {
        this.spacing = spacing;
        this.size = 2 * maxItems + 1;
        this.start = new Int32Array(this.size + 1);
        this.entries = new Int32Array(maxItems);
    }
    key(xi, yi, zi) {
        return ((Math.imul(xi, 92837111) ^ Math.imul(yi, 689287499) ^ Math.imul(zi, 283923481)) >>> 0) % this.size;  // keep in sync with findPairs
    }
    build(x, count) {
        const s = this.spacing, st = this.start;
        st.fill(0);
        for (let i = 0; i < count; i++) {
            st[this.key(Math.floor(x[3 * i] / s), Math.floor(x[3 * i + 1] / s), Math.floor(x[3 * i + 2] / s))]++;
        }
        let acc = 0;
        for (let k = 0; k < this.size; k++) { acc += st[k]; st[k] = acc; }
        st[this.size] = acc;
        for (let i = 0; i < count; i++) {
            const k = this.key(Math.floor(x[3 * i] / s), Math.floor(x[3 * i + 1] / s), Math.floor(x[3 * i + 2] / s));
            st[k]--;
            this.entries[st[k]] = i;
        }
    }
}

// ------------------------------------------------------------------ solver
export class LiveSim {
    /**
     * @param {object} o
     *   kind: 'cloth' | 'tet'
     *   rest: Float32Array (numVerts*3) rest positions
     *   numSurface: vertices that the renderer shows (the first numSurface)
     *   tris: surface triangle indices (cloth: used for stretch + bending)
     *   tets: tet indices (kind 'tet')
     *   comp: per-vertex component id (sheet / letter)
     *   pins: vertex ids held in place
     *   colliders: analytic static colliders
     *   params: compliances, damping, friction, radii
     */
    constructor(o) {
        this.kind = o.kind;
        const n = this.n = o.rest.length / 3;
        this.numSurface = o.numSurface ?? n;
        this.rest = o.rest;
        this.comp = o.comp;
        this.colliders = o.colliders || [];
        this.p = Object.assign({ bendCompliance: 1e-4, edgeCompliance: 0, volCompliance: 0, damping: 0.3,
            friction: 0.5, thickness: 0.003, selfRadius: 0.01, grabRadius: 0.05, grabStiffness: 0.35,
            compressCompliance: 2e-5, sheetGap: 0.004, clothFriction: 0.6 }, o.params || {});
        this.x = new Float32Array(n * 3);
        this.prev = new Float32Array(n * 3);
        this.v = new Float32Array(n * 3);
        this.w = new Float32Array(n).fill(1);
        this.time = 0;
        this.substeps = o.kind === 'tet' ? 10 : 12;
        this.minSub = 7; this.maxSub = o.kind === 'tet' ? 14 : 16;
        this.cost = 0;

        const edgeMap = new Map();
        const ea = [], eb = [];
        const addEdge = (a, b) => {
            const lo = Math.min(a, b), hi = Math.max(a, b), k = lo * n + hi;
            let e = edgeMap.get(k);
            if (e === undefined) { e = ea.length; edgeMap.set(k, e); ea.push(lo); eb.push(hi); }
            return e;
        };
        const ba = [], bb = [];
        if (o.kind === 'cloth') {
            const opp = [];
            const t = o.tris;
            for (let f = 0; f < t.length; f += 3) {
                for (let k = 0; k < 3; k++) {
                    const a = t[f + k], b = t[f + (k + 1) % 3], c = t[f + (k + 2) % 3];
                    const e = addEdge(a, b);
                    if (opp[e] === undefined) opp[e] = c;
                    else if (opp[e] !== c) { ba.push(opp[e]); bb.push(c); }
                }
            }
        } else {
            const t = o.tets;
            const nt = t.length / 4;
            this.tets = Int32Array.from(t);
            this.restVol = new Float32Array(nt);
            this.restVol0 = this.restVol;
            const mass = new Float32Array(n);
            for (let i = 0; i < nt; i++) {
                const id = [t[4 * i], t[4 * i + 1], t[4 * i + 2], t[4 * i + 3]];
                for (let a = 0; a < 4; a++) for (let b = a + 1; b < 4; b++) addEdge(id[a], id[b]);
                const vol = this.tetVolume(this.rest, id[0], id[1], id[2], id[3]);
                this.restVol[i] = vol;
                for (const k of id) mass[k] += Math.abs(vol) / 4;
            }
            let mean = 0;
            for (let i = 0; i < n; i++) mean += mass[i];
            mean /= n;
            for (let i = 0; i < n; i++) this.w[i] = mass[i] > 0 ? mean / mass[i] : 0;
        }
        const mk = (A, B) => {
            const L = new Float32Array(A.length);
            for (let i = 0; i < A.length; i++) L[i] = this.dist(this.rest, A[i], B[i]);
            return { a: Int32Array.from(A), b: Int32Array.from(B), L, L0: L.slice(), Ls: L.slice(), Lt: L.slice() };
        };
        this.stretch = mk(ea, eb);
        this.bend = mk(ba, bb);
        for (const i of o.pins || []) this.w[i] = 0;
        this.w0 = this.w.slice();
        // long-range attachments (Kim et al. 2012): no vertex may drift further from its nearest pin
        // than it was at rest. Keeps a hanging curtain from sagging even with few substeps.
        const pins = o.pins || [];
        if (pins.length) {
            const ti = [], tp = [], tl = [];
            for (let i = 0; i < n; i++) {
                if (this.w[i] === 0) continue;
                let best = -1, bd = Infinity;
                for (const q of pins) {
                    if (this.comp[q] !== this.comp[i]) continue;
                    const d = this.dist(this.rest, i, q);
                    if (d < bd) { bd = d; best = q; }
                }
                if (best >= 0) { ti.push(i); tp.push(best); tl.push(bd); }
            }
            this.tether = { i: Int32Array.from(ti), p: Int32Array.from(tp), L0: Float32Array.from(tl), L: Float32Array.from(tl) };
        }
        this.pinned = new Uint8Array(n);
        for (const i of o.pins || []) this.pinned[i] = 1;

        // shape matching (Müller et al. 2005) per letter: a global pull towards the best rigid fit of the
        // rest shape. Gives the jelly body-scale stiffness that a few XPBD substeps alone cannot.
        if (o.kind === 'tet' && this.p.shapeStiffness > 0) {
            const nc = Math.max(...this.comp) + 1, groups = [];
            for (let c = 0; c < nc; c++) {
                const ids = [];
                for (let i = 0; i < n; i++) if (this.comp[i] === c) ids.push(i);
                let mt = 0;
                const c0 = [0, 0, 0];
                for (const i of ids) { const m = 1 / this.w0[i]; mt += m; for (let k = 0; k < 3; k++) c0[k] += m * this.rest[3 * i + k]; }
                for (let k = 0; k < 3; k++) c0[k] /= mt;
                groups.push({ ids: Int32Array.from(ids), c0, mt, q: [0, 0, 0, 1] });
            }
            this.shapes = groups;
        }
        this.selfCount = n;  // letters collide with every particle, interior ones included, so they cannot tunnel
        if (o.kind === 'cloth') {
            // vertex-triangle contacts between sheets (particles alone leak through a 3 cm grid)
            this.tris = Int32Array.from(o.tris);
            const nt = this.tris.length / 3;
            // largest distance from a triangle's centroid to its corners at rest (×1.6 for stretch)
            let tr = 0;
            for (let f = 0; f < nt; f++) {
                const t = this.tris;
                let gx = 0, gy = 0, gz = 0;
                for (let k = 0; k < 3; k++) { gx += this.rest[3 * t[3 * f + k]]; gy += this.rest[3 * t[3 * f + k] + 1]; gz += this.rest[3 * t[3 * f + k] + 2]; }
                gx /= 3; gy /= 3; gz /= 3;
                for (let k = 0; k < 3; k++) {
                    const i = t[3 * f + k];
                    tr = Math.max(tr, Math.hypot(this.rest[3 * i] - gx, this.rest[3 * i + 1] - gy, this.rest[3 * i + 2] - gz));
                }
            }
            this.triRadius = tr * 1.6;
            this.triHash = new SpatialHash(this.p.sheetGap + 0.03 + this.triRadius, nt);
            this.frame = 0;
            // vertex, triangle, side (+1 / -1) triples, in three round-robin parts
            this.vtParts = [0, 1, 2].map(() => ({ vt: new Int32Array(1 << 14), m: 0, sides: new Map() }));
            // stacked sheets: which side of a sheet an upper sheet belongs on, from the rest normal
            if (this.p.stacked) {
                const t = this.tris, r = this.rest;
                const ux = r[3 * t[1]] - r[3 * t[0]], uy = r[3 * t[1] + 1] - r[3 * t[0] + 1], uz = r[3 * t[1] + 2] - r[3 * t[0] + 2];
                const vx = r[3 * t[2]] - r[3 * t[0]], vy = r[3 * t[2] + 1] - r[3 * t[0] + 1], vz = r[3 * t[2] + 2] - r[3 * t[0] + 2];
                this.upSide = (uz * vx - ux * vz) >= 0 ? 1 : -1;   // sign of the normal's y
            }
        }
        this.hash = new SpatialHash(this.p.selfRadius * 1.6, this.selfCount);
        this.pairs = new Int32Array(1 << 16);
        this.pairRest = new Float32Array(1 << 15);
        this.numPairs = 0;
        this.grab = null;
    }

    dist(x, a, b) {
        const dx = x[3 * a] - x[3 * b], dy = x[3 * a + 1] - x[3 * b + 1], dz = x[3 * a + 2] - x[3 * b + 2];
        return Math.sqrt(dx * dx + dy * dy + dz * dz);
    }
    tetVolume(x, a, b, c, d) {
        const ax = x[3 * a], ay = x[3 * a + 1], az = x[3 * a + 2];
        const ux = x[3 * b] - ax, uy = x[3 * b + 1] - ay, uz = x[3 * b + 2] - az;
        const vx = x[3 * c] - ax, vy = x[3 * c + 1] - ay, vz = x[3 * c + 2] - az;
        const wx = x[3 * d] - ax, wy = x[3 * d + 1] - ay, wz = x[3 * d + 2] - az;
        return ((uy * vz - uz * vy) * wx + (uz * vx - ux * vz) * wy + (ux * vy - uy * vx) * wz) / 6;
    }

    /** Start from a displayed state. pos/vel cover the first numSurface vertices. */
    start(pos, vel) {
        const ns = this.numSurface, n = this.n;
        this.x.set(pos.subarray(0, ns * 3));
        this.v.fill(0);
        if (vel) this.v.set(vel.subarray(0, ns * 3));
        this.w.set(this.w0);
        if (ns < n) {
            this.stretch.L.set(this.stretch.L0);
            this.restVol = this.restVol0;
            this.fitInterior();
            // then relax the interior against the (fixed) deformed surface
            this.w.fill(0, 0, ns);
            for (let it = 0; it < 40; it++) {
                this.solveDistances(this.stretch, 0, 1);
                this.solveVolumes(0, 1);
            }
            this.w.set(this.w0);
        }
        this.grab = null;
        this.time = 0;
        this.frame = 0;
        if (this.vtParts) for (const P of this.vtParts) { P.m = 0; P.sides = new Map(); }
        if (this.shapes) for (const gr of this.shapes) { gr.q = [0, 0, 0, 1]; this.fitShape(gr, 60); }
        // The baked frame is not at rest (NeDO leaves some edges stretched or squashed). Correcting
        // that in one substep would fling particles, so rest lengths blend from what is on screen.
        // Stretched cloth keeps its stretch (it reads as the same sheet, and shrinking it would pull the
        // layers apart); compressed edges relax back to rest.
        for (const c of [this.stretch, this.bend]) {
            for (let k = 0; k < c.L.length; k++) {
                c.Ls[k] = this.dist(this.x, c.a[k], c.b[k]);
                c.Lt[k] = this.kind === 'cloth' ? Math.max(c.L0[k], c.Ls[k]) : c.L0[k];
            }
        }
        if (this.tets) {
            const t = this.tets;
            this.restVolS = new Float32Array(this.restVol0.length);
            for (let e = 0; e < t.length / 4; e++) this.restVolS[e] = this.tetVolume(this.x, t[4 * e], t[4 * e + 1], t[4 * e + 2], t[4 * e + 3]);
            this.restVol = new Float32Array(this.restVol0.length);
        }
        this.blendRest(0);
        if (this.tether) {
            // gathered rings sit closer together than at rest: never tighten a tether past where it starts
            const { i: I, p: P, L0, L } = this.tether;
            for (let k = 0; k < I.length; k++) L[k] = Math.max(L0[k], this.dist(this.x, I[k], P[k]));
        }
        this.limitSpeed();
    }

    // Interior tet vertices are not in the bake: place them with each letter's best-fit rigid motion.
    fitInterior() {
        const ns = this.numSurface, n = this.n, x = this.x, r = this.rest, comp = this.comp, v = this.v;
        const nc = Math.max(...comp) + 1;
        for (let c = 0; c < nc; c++) {
            let cnt = 0;
            const c0 = [0, 0, 0], c1 = [0, 0, 0], vm = [0, 0, 0];
            for (let i = 0; i < ns; i++) if (comp[i] === c) {
                for (let k = 0; k < 3; k++) { c0[k] += r[3 * i + k]; c1[k] += x[3 * i + k]; vm[k] += v[3 * i + k]; }
                cnt++;
            }
            if (!cnt) continue;
            for (let k = 0; k < 3; k++) { c0[k] /= cnt; c1[k] /= cnt; vm[k] /= cnt; }
            const A = new Array(9).fill(0);
            for (let i = 0; i < ns; i++) if (comp[i] === c) {
                for (let col = 0; col < 3; col++) {
                    const qv = r[3 * i + col] - c0[col];
                    for (let row = 0; row < 3; row++) A[3 * col + row] += (x[3 * i + row] - c1[row]) * qv;
                }
            }
            const [qx, qy, qz, qw] = quatFromRotationFit(A, [0, 0, 0, 1]);
            const R = [
                1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + qz * qw), 2 * (qx * qz - qy * qw),
                2 * (qx * qy - qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz + qx * qw),
                2 * (qx * qz + qy * qw), 2 * (qy * qz - qx * qw), 1 - 2 * (qx * qx + qy * qy),
            ];
            for (let i = ns; i < n; i++) if (comp[i] === c) {
                const d0 = r[3 * i] - c0[0], d1 = r[3 * i + 1] - c0[1], d2 = r[3 * i + 2] - c0[2];
                for (let k = 0; k < 3; k++) {
                    x[3 * i + k] = c1[k] + R[k] * d0 + R[3 + k] * d1 + R[6 + k] * d2;
                    v[3 * i + k] = vm[k];
                }
            }
        }
    }

    // ---------------------------------------------------------------- grabbing
    /** Grab a patch around vertex `hit` (same component, within grabRadius at rest). */
    grabStart(hit, point) {
        const r = this.rest, comp = this.comp, R = this.p.grabRadius, ids = [], off = [];
        const hx = r[3 * hit], hy = r[3 * hit + 1], hz = r[3 * hit + 2];
        for (let i = 0; i < this.n; i++) {
            if (comp[i] !== comp[hit] || this.pinned[i]) continue;
            const dx = r[3 * i] - hx, dy = r[3 * i + 1] - hy, dz = r[3 * i + 2] - hz;
            if (dx * dx + dy * dy + dz * dz > R * R) continue;
            ids.push(i);
            off.push(this.x[3 * i] - point[0], this.x[3 * i + 1] - point[1], this.x[3 * i + 2] - point[2]);
        }
        if (!ids.length) return false;
        this.grab = { ids, off, target: point.slice(), from: point.slice() };
        return true;
    }
    grabMove(point) { if (this.grab) this.grab.target = point.slice(); }
    grabEnd() { this.grab = null; }
    /** Where the grabbed patch actually is (it trails the cursor when the cloth pulls back). */
    grabPoint(out) {
        const g = this.grab, x = this.x;
        out[0] = out[1] = out[2] = 0;
        for (let k = 0; k < g.ids.length; k++) {
            const j = 3 * g.ids[k];
            out[0] += x[j] - g.off[3 * k]; out[1] += x[j + 1] - g.off[3 * k + 1]; out[2] += x[j + 2] - g.off[3 * k + 2];
        }
        out[0] /= g.ids.length; out[1] /= g.ids.length; out[2] /= g.ids.length;
        return out;
    }

    // ---------------------------------------------------------------- stepping
    step(dt) {
        if (dt <= 0) return;
        const t0 = performance.now();
        const nSub = this.substeps, h = dt / nSub;
        if (!this.blended) this.blendRest(Math.min(1, this.time / 0.6));
        this.findPairs();
        // contact candidates carry a 3 cm margin, so each vertex's only need refreshing every third frame
        if (this.tris) {
            if (this.frame === 0) { this.findVT(0); this.findVT(1); this.findVT(2); }
            else this.findVT(this.frame % 3);
            this.frame++;
        }
        const n = this.n, x = this.x, prev = this.prev, v = this.v, w = this.w;
        const damp = Math.exp(-this.p.damping * h);
        const g = this.grab;
        for (let s = 0; s < nSub; s++) {
            for (let i = 0; i < n; i++) {
                const j = 3 * i;
                prev[j] = x[j]; prev[j + 1] = x[j + 1]; prev[j + 2] = x[j + 2];
                if (w[i] === 0) continue;
                v[j + 1] += GRAVITY * h;
                v[j] *= damp; v[j + 1] *= damp; v[j + 2] *= damp;
                x[j] += v[j] * h; x[j + 1] += v[j + 1] * h; x[j + 2] += v[j + 2] * h;
            }
            if (g) {
                const a = (s + 1) / nSub;
                const tx = g.from[0] + (g.target[0] - g.from[0]) * a;
                const ty = g.from[1] + (g.target[1] - g.from[1]) * a;
                const tz = g.from[2] + (g.target[2] - g.from[2]) * a;
                // a stiff spring, not a hard pin: the patch gives way when the rest of the body pulls back
                const k0 = this.p.grabStiffness;
                for (let k = 0; k < g.ids.length; k++) {
                    const j = 3 * g.ids[k];
                    x[j] += (tx + g.off[3 * k] - x[j]) * k0;
                    x[j + 1] += (ty + g.off[3 * k + 1] - x[j + 1]) * k0;
                    x[j + 2] += (tz + g.off[3 * k + 2] - x[j + 2]) * k0;
                }
            }
            if (this.kind === 'tet') this.solveDistances(this.stretch, this.p.edgeCompliance, h);
            else {
                // two passes: a pulled corner stays cloth-like instead of stretching into a tongue
                this.solveDistances(this.stretch, 0, h, this.p.compressCompliance);
                if (this.grab) this.solveDistances(this.stretch, 0, h, this.p.compressCompliance);
            }
            if (this.kind === 'cloth') this.solveDistances(this.bend, this.p.bendCompliance, h);
            else this.solveVolumes(this.p.volCompliance, h);
            if (this.shapes) this.solveShapes();
            if (this.tether) this.solveTethers();
            this.solveSelf(h);
            if (this.tris) this.solveVT(h);
            this.solveColliders();
            const ih = 1 / h;
            for (let i = 0, m = 3 * n; i < m; i++) v[i] = (x[i] - prev[i]) * ih;
            this.limitSpeed();
        }
        if (g) g.from = g.target.slice();
        this.time += dt;
        // keep the frame budget: trade substeps for speed on slow devices
        const ms = performance.now() - t0;
        this.cost = this.cost ? this.cost * 0.9 + ms * 0.1 : ms;
        if (this.cost > 11 && this.substeps > this.minSub) { this.substeps--; this.cost *= 0.85; }
        else if (this.cost < 5 && this.substeps < this.maxSub) { this.substeps++; this.cost *= 1.15; }
    }

    blendRest(u) {
        const s = u >= 1 ? 1 : u * u * (3 - 2 * u);
        for (const c of [this.stretch, this.bend]) {
            const L = c.L, Lt = c.Lt, Ls = c.Ls;
            for (let k = 0; k < L.length; k++) L[k] = Ls[k] + (Lt[k] - Ls[k]) * s;
        }
        if (this.tets) {
            const v = this.restVol, v0 = this.restVol0, vs = this.restVolS;
            for (let e = 0; e < v.length; e++) v[e] = vs[e] + (v0[e] - vs[e]) * s;
        }
        this.blended = u >= 1;
    }

    limitSpeed() {
        const v = this.v, m2 = MAX_SPEED * MAX_SPEED;
        for (let i = 0, m = this.n * 3; i < m; i += 3) {
            const s2 = v[i] * v[i] + v[i + 1] * v[i + 1] + v[i + 2] * v[i + 2];
            if (s2 > m2) { const k = MAX_SPEED / Math.sqrt(s2); v[i] *= k; v[i + 1] *= k; v[i + 2] *= k; }
        }
    }

    // compressCompliance: cloth barely resists compression; a stiff compressed edge would snap-buckle
    solveDistances(c, compliance, h, compressCompliance = compliance) {
        const { a: A, b: B, L } = c, x = this.x, w = this.w, alpha = compliance / (h * h), alphaC = compressCompliance / (h * h);
        for (let k = 0, m = A.length; k < m; k++) {
            const i = A[k], j = B[k], wi = w[i], wj = w[j], ws = wi + wj;
            if (ws === 0) continue;
            const i3 = 3 * i, j3 = 3 * j;
            const dx = x[i3] - x[j3], dy = x[i3 + 1] - x[j3 + 1], dz = x[i3 + 2] - x[j3 + 2];
            const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
            if (len < 1e-12) continue;
            const C = len - L[k];
            const s = -C / (ws + (C < 0 ? alphaC : alpha)) / len;
            x[i3] += dx * s * wi; x[i3 + 1] += dy * s * wi; x[i3 + 2] += dz * s * wi;
            x[j3] -= dx * s * wj; x[j3 + 1] -= dy * s * wj; x[j3 + 2] -= dz * s * wj;
        }
    }

    // best rigid fit of one letter's rest shape to its current particles: centre + rotation (gr.q)
    fitShape(gr, iters) {
        const x = this.x, r = this.rest, w0 = this.w0, A = this.fitA || (this.fitA = new Array(9));
        const ids = gr.ids, c0 = gr.c0;
        let cx = 0, cy = 0, cz = 0;
        for (let k = 0; k < ids.length; k++) {
            const i = ids[k], m = 1 / w0[i];
            cx += m * x[3 * i]; cy += m * x[3 * i + 1]; cz += m * x[3 * i + 2];
        }
        cx /= gr.mt; cy /= gr.mt; cz /= gr.mt;
        A.fill(0);
        for (let k = 0; k < ids.length; k++) {
            const i = ids[k], m = 1 / w0[i];
            const px = m * (x[3 * i] - cx), py = m * (x[3 * i + 1] - cy), pz = m * (x[3 * i + 2] - cz);
            const qx = r[3 * i] - c0[0], qy = r[3 * i + 1] - c0[1], qz = r[3 * i + 2] - c0[2];
            A[0] += px * qx; A[1] += py * qx; A[2] += pz * qx;
            A[3] += px * qy; A[4] += py * qy; A[5] += pz * qy;
            A[6] += px * qz; A[7] += py * qz; A[8] += pz * qz;
        }
        quatFromRotationFit(A, gr.q, iters);
        return [cx, cy, cz];
    }

    solveShapes() {
        // ease in: a letter the bake left squashed recovers like jelly instead of springing off the floor
        const ramp = Math.min(1, this.time / 1.2);
        const x = this.x, r = this.rest, w = this.w, a = this.p.shapeStiffness * ramp * ramp;
        for (const gr of this.shapes) {
            const ids = gr.ids, c0 = gr.c0;
            const [cx, cy, cz] = this.fitShape(gr, 3);
            const [qx, qy, qz, qw] = gr.q;
            const R0 = 1 - 2 * (qy * qy + qz * qz), R1 = 2 * (qx * qy + qz * qw), R2 = 2 * (qx * qz - qy * qw);
            const R3 = 2 * (qx * qy - qz * qw), R4 = 1 - 2 * (qx * qx + qz * qz), R5 = 2 * (qy * qz + qx * qw);
            const R6 = 2 * (qx * qz + qy * qw), R7 = 2 * (qy * qz - qx * qw), R8 = 1 - 2 * (qx * qx + qy * qy);
            for (let k = 0; k < ids.length; k++) {
                const i = ids[k];
                if (w[i] === 0) continue;
                const dx = r[3 * i] - c0[0], dy = r[3 * i + 1] - c0[1], dz = r[3 * i + 2] - c0[2];
                const gx = cx + R0 * dx + R3 * dy + R6 * dz, gy = cy + R1 * dx + R4 * dy + R7 * dz, gz = cz + R2 * dx + R5 * dy + R8 * dz;
                x[3 * i] += (gx - x[3 * i]) * a; x[3 * i + 1] += (gy - x[3 * i + 1]) * a; x[3 * i + 2] += (gz - x[3 * i + 2]) * a;
            }
        }
    }

    solveTethers() {
        const { i: I, p: P, L } = this.tether, x = this.x, w = this.w;
        for (let k = 0, m = I.length; k < m; k++) {
            const i = I[k];
            if (w[i] === 0) continue;
            const i3 = 3 * I[k], p3 = 3 * P[k];
            const dx = x[i3] - x[p3], dy = x[i3 + 1] - x[p3 + 1], dz = x[i3 + 2] - x[p3 + 2];
            const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
            if (d <= L[k]) continue;
            const s = (L[k] - d) / d;
            x[i3] += dx * s; x[i3 + 1] += dy * s; x[i3 + 2] += dz * s;
        }
    }

    solveVolumes(compliance, h) {
        const t = this.tets, x = this.x, w = this.w, rv = this.restVol, alpha = compliance / (h * h);
        const g = new Float64Array(12);
        for (let e = 0, nt = rv.length; e < nt; e++) {
            const i0 = t[4 * e], i1 = t[4 * e + 1], i2 = t[4 * e + 2], i3 = t[4 * e + 3];
            const ax = x[3 * i0], ay = x[3 * i0 + 1], az = x[3 * i0 + 2];
            const bx = x[3 * i1], by = x[3 * i1 + 1], bz = x[3 * i1 + 2];
            const cx = x[3 * i2], cy = x[3 * i2 + 1], cz = x[3 * i2 + 2];
            const dx = x[3 * i3], dy = x[3 * i3 + 1], dz = x[3 * i3 + 2];
            // gradient of 6·vol for each corner: the area normal of the opposite face
            const cross = (o, px, py, pz, qx, qy, qz) => { g[o] = py * qz - pz * qy; g[o + 1] = pz * qx - px * qz; g[o + 2] = px * qy - py * qx; };
            cross(0, dx - bx, dy - by, dz - bz, cx - bx, cy - by, cz - bz);
            cross(3, cx - ax, cy - ay, cz - az, dx - ax, dy - ay, dz - az);
            cross(6, dx - ax, dy - ay, dz - az, bx - ax, by - ay, bz - az);
            cross(9, bx - ax, by - ay, bz - az, cx - ax, cy - ay, cz - az);
            const w0 = w[i0], w1 = w[i1], w2 = w[i2], w3 = w[i3];
            const sq = (o) => g[o] * g[o] + g[o + 1] * g[o + 1] + g[o + 2] * g[o + 2];
            const ws = (w0 * sq(0) + w1 * sq(3) + w2 * sq(6) + w3 * sq(9)) / 36;
            if (ws === 0) continue;
            const ux = bx - ax, uy = by - ay, uz = bz - az, vx = cx - ax, vy = cy - ay, vz = cz - az;
            const vol = ((uy * vz - uz * vy) * (dx - ax) + (uz * vx - ux * vz) * (dy - ay) + (ux * vy - uy * vx) * (dz - az)) / 6;
            const s = -(vol - rv[e]) / (ws + alpha) / 6;
            x[3 * i0] += g[0] * s * w0; x[3 * i0 + 1] += g[1] * s * w0; x[3 * i0 + 2] += g[2] * s * w0;
            x[3 * i1] += g[3] * s * w1; x[3 * i1 + 1] += g[4] * s * w1; x[3 * i1 + 2] += g[5] * s * w1;
            x[3 * i2] += g[6] * s * w2; x[3 * i2 + 1] += g[7] * s * w2; x[3 * i2 + 2] += g[8] * s * w2;
            x[3 * i3] += g[9] * s * w3; x[3 * i3 + 1] += g[10] * s * w3; x[3 * i3 + 2] += g[11] * s * w3;
        }
    }

    // candidate self-contact pairs, once per frame (a margin covers the motion within the frame)
    findPairs() {
        const x = this.x, cnt = this.selfCount, hash = this.hash, s = hash.spacing, inv = 1 / s, size = hash.size;
        const r = this.p.selfRadius, q2 = (r * 1.6) ** 2, comp = this.comp, rest = this.rest, tet = this.kind === 'tet';
        hash.build(x, cnt);
        let np = 0, pairs = this.pairs, pr = this.pairRest;
        const st = hash.start, en = hash.entries;
        for (let i = 0; i < cnt; i++) {
            const xi = x[3 * i], yi = x[3 * i + 1], zi = x[3 * i + 2], ci = comp[i];
            const cx = Math.floor(xi * inv), cy = Math.floor(yi * inv), cz = Math.floor(zi * inv);
            let budget = 400;   // bounded work per particle, even inside a crumpled pile
            for (let ax = cx - 1; ax <= cx + 1 && budget > 0; ax++) {
                const hx = Math.imul(ax, 92837111);
                for (let ay = cy - 1; ay <= cy + 1; ay++) {
                    const hxy = hx ^ Math.imul(ay, 689287499);
                    for (let az = cz - 1; az <= cz + 1; az++) {
                        const k = ((hxy ^ Math.imul(az, 283923481)) >>> 0) % size;
                        for (let e = st[k], e1 = st[k + 1]; e < e1 && budget-- > 0; e++) {
                            const j = en[e];
                            if (j <= i) continue;
                            const same = ci === comp[j];
                            if (tet ? same : !same) continue;
                            const dx = x[3 * j] - xi, dy = x[3 * j + 1] - yi, dz = x[3 * j + 2] - zi;
                            if (dx * dx + dy * dy + dz * dz > q2) continue;
                            let rd = r;
                            if (same) {
                                const ex = rest[3 * i] - rest[3 * j], ey = rest[3 * i + 1] - rest[3 * j + 1], ez = rest[3 * i + 2] - rest[3 * j + 2];
                                const rl = Math.sqrt(ex * ex + ey * ey + ez * ez);
                                if (rl < r * 0.25) continue;
                                if (rl < r) rd = rl;
                            }
                            if (2 * np + 2 > pairs.length) {
                                if (pairs.length >= 2 * 16 * cnt) continue;  // hard cap
                                const p2 = new Int32Array(pairs.length * 2); p2.set(pairs); this.pairs = pairs = p2;
                                const r2 = new Float32Array(pr.length * 2); r2.set(pr); this.pairRest = pr = r2;
                            }
                            pairs[2 * np] = i; pairs[2 * np + 1] = j; pr[np] = rd;
                            np++;
                        }
                    }
                }
            }
        }
        this.numPairs = np;
    }

    // candidate vertex-triangle contacts for this frame, each with the side the vertex must stay on
    // Refreshes the candidates of one third of the vertices (v % 3 === part) per call, so the cost
    // of a dense stack of sheets is spread over three frames.
    findVT(part) {
        const x = this.x, t = this.tris, nt = t.length / 3, hash = this.triHash, s = hash.spacing, inv = 1 / s;
        const comp = this.comp, rest = this.rest, r = this.p.sheetGap, reach = r + 0.03;
        const reach2 = (reach + this.triRadius) ** 2;
        // bucket triangles by the cell of their centroid; a triangle is < 0.05 across, so a vertex
        // only has to look in its own cell and the 26 around it
        const cx = new Float32Array(nt * 3);
        for (let f = 0; f < nt; f++) for (let k = 0; k < 3; k++) cx[3 * f + k] = (x[3 * t[3 * f] + k] + x[3 * t[3 * f + 1] + k] + x[3 * t[3 * f + 2] + k]) / 3;
        hash.build(cx, nt);
        const st = hash.start, en = hash.entries, size = hash.size, stacked = !!this.p.stacked, up = this.upSide;
        const P = this.vtParts[part];
        const sides = P.sides, next = new Map();
        let m = 0, vt = P.vt;
        for (let v = part; v < this.n; v += 3) {
            const px = x[3 * v], py = x[3 * v + 1], pz = x[3 * v + 2], cv = comp[v];
            // sheets lying in a pile on the floor fight the floor contact and crumple; the renderer's
            // per-sheet depth bias keeps their order readable there instead
            if (py < 0.05) continue;
            const ix = Math.floor(px * inv), iy = Math.floor(py * inv), iz = Math.floor(pz * inv);
            let budget = 900;
            for (let ax = ix - 1; ax <= ix + 1 && budget > 0; ax++) {
                const hx = Math.imul(ax, 92837111);
                for (let ay = iy - 1; ay <= iy + 1; ay++) {
                    const hxy = hx ^ Math.imul(ay, 689287499);
                    for (let az = iz - 1; az <= iz + 1; az++) {
                        const key = ((hxy ^ Math.imul(az, 283923481)) >>> 0) % size;
                        for (let e = st[key], e1 = st[key + 1]; e < e1 && budget-- > 0; e++) {
                            const f = en[e];
                            const qx = px - cx[3 * f], qy = py - cx[3 * f + 1], qz = pz - cx[3 * f + 2];
                            if (qx * qx + qy * qy + qz * qz > reach2) continue;
                            const a = t[3 * f], b = t[3 * f + 1], c = t[3 * f + 2];
                            if (a === v || b === v || c === v) continue;
                            const ct = comp[a];
                            // a fold of the same sheet: skip triangles that are its rest neighbours
                            if (ct === cv && Math.min(this.dist(rest, v, a), this.dist(rest, v, b), this.dist(rest, v, c)) < 0.06) continue;
                            const d = this.triSide(v, a, b, c, reach);
                            if (d !== d) continue;   // NaN: not over this triangle
                            // keep the side a contact had when first seen; near-ties between stacked
                            // sheets follow the stacking order
                            const pk = v * nt + f;
                            let want = sides.get(pk);
                            // a vertex that is clearly through the sheet stays there: hauling it back
                            // across a pile of other layers would crumple everything in between
                            if (want !== undefined && want * d < -2 * r) want = undefined;
                            if (want === undefined) want = stacked && ct !== cv && Math.abs(d) < 0.3 * r ? (cv > ct ? up : -up) : (d >= 0 ? 1 : -1);
                            next.set(pk, want);
                            if (3 * m + 3 > vt.length) {
                                if (vt.length >= 3 * 8 * this.n) continue;   // hard cap: never let a pile-up stall the page
                                const g = new Int32Array(vt.length * 2); g.set(vt); P.vt = vt = g;
                            }
                            vt[3 * m] = v; vt[3 * m + 1] = f; vt[3 * m + 2] = want; m++;
                        }
                    }
                }
            }
        }
        P.m = m;
        P.sides = next;
    }

    // signed distance of the vertex from triangle abc, if it projects inside it within `reach`; else NaN
    triSide(v, a, b, c, reach) {
        const x = this.x;
        const ax = x[3 * a], ay = x[3 * a + 1], az = x[3 * a + 2];
        const e1x = x[3 * b] - ax, e1y = x[3 * b + 1] - ay, e1z = x[3 * b + 2] - az;
        const e2x = x[3 * c] - ax, e2y = x[3 * c + 1] - ay, e2z = x[3 * c + 2] - az;
        let nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
        const nl = Math.sqrt(nx * nx + ny * ny + nz * nz);
        if (nl < 1e-12) return NaN;
        nx /= nl; ny /= nl; nz /= nl;
        const qx = x[3 * v] - ax, qy = x[3 * v + 1] - ay, qz = x[3 * v + 2] - az;
        const d = qx * nx + qy * ny + qz * nz;
        if (Math.abs(d) > reach) return NaN;
        const d00 = e1x * e1x + e1y * e1y + e1z * e1z, d01 = e1x * e2x + e1y * e2y + e1z * e2z, d11 = e2x * e2x + e2y * e2y + e2z * e2z;
        const d20 = qx * e1x + qy * e1y + qz * e1z, d21 = qx * e2x + qy * e2y + qz * e2z;
        const den = d00 * d11 - d01 * d01;
        const bv = (d11 * d20 - d01 * d21) / den, bw = (d00 * d21 - d01 * d20) / den;
        if (bv < -0.05 || bw < -0.05 || bv + bw > 1.05) return NaN;
        return d;
    }

    solveVT(h) {
        const x = this.x, p = this.prev, w = this.w, t = this.tris, mu = this.p.clothFriction;
        const r = this.p.sheetGap * Math.min(1, this.time / 0.6), maxPush = 1.5 * h;
        for (const P of this.vtParts) for (let k = 0, vt = P.vt; k < P.m; k++) {
            const v = vt[3 * k], f = vt[3 * k + 1], side = vt[3 * k + 2];
            const a = t[3 * f], b = t[3 * f + 1], c = t[3 * f + 2];
            const ax = x[3 * a], ay = x[3 * a + 1], az = x[3 * a + 2];
            const e1x = x[3 * b] - ax, e1y = x[3 * b + 1] - ay, e1z = x[3 * b + 2] - az;
            const e2x = x[3 * c] - ax, e2y = x[3 * c + 1] - ay, e2z = x[3 * c + 2] - az;
            let nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
            const nl = Math.sqrt(nx * nx + ny * ny + nz * nz);
            if (nl < 1e-12) continue;
            nx *= side / nl; ny *= side / nl; nz *= side / nl;
            const qx = x[3 * v] - ax, qy = x[3 * v + 1] - ay, qz = x[3 * v + 2] - az;
            const d = qx * nx + qy * ny + qz * nz;
            if (d >= r || d < -2 * this.p.sheetGap) continue;
            // barycentric weights of the projection, clamped into the triangle
            const d00 = e1x * e1x + e1y * e1y + e1z * e1z, d01 = e1x * e2x + e1y * e2y + e1z * e2z, d11 = e2x * e2x + e2y * e2y + e2z * e2z;
            const d20 = qx * e1x + qy * e1y + qz * e1z, d21 = qx * e2x + qy * e2y + qz * e2z;
            const den = d00 * d11 - d01 * d01;
            let bv = (d11 * d20 - d01 * d21) / den, bw = (d00 * d21 - d01 * d20) / den;
            if (bv < -0.1 || bw < -0.1 || bv + bw > 1.1) continue;     // slid off this triangle
            bv = Math.min(Math.max(bv, 0), 1); bw = Math.min(Math.max(bw, 0), 1 - bv);
            const bu = 1 - bv - bw;
            const wv = w[v], wa = w[a], wb = w[b], wc = w[c];
            const ws = wv + wa * bu * bu + wb * bv * bv + wc * bw * bw;
            if (ws === 0) continue;
            const C = Math.min(r - d, maxPush);
            // friction: cancel the sliding of the vertex over the sheet this substep, up to mu × push
            const sx = (x[3 * v] - p[3 * v]) - bu * (x[3 * a] - p[3 * a]) - bv * (x[3 * b] - p[3 * b]) - bw * (x[3 * c] - p[3 * c]);
            const sy = (x[3 * v + 1] - p[3 * v + 1]) - bu * (x[3 * a + 1] - p[3 * a + 1]) - bv * (x[3 * b + 1] - p[3 * b + 1]) - bw * (x[3 * c + 1] - p[3 * c + 1]);
            const sz = (x[3 * v + 2] - p[3 * v + 2]) - bu * (x[3 * a + 2] - p[3 * a + 2]) - bv * (x[3 * b + 2] - p[3 * b + 2]) - bw * (x[3 * c + 2] - p[3 * c + 2]);
            const sn = sx * nx + sy * ny + sz * nz;
            let tx = sx - sn * nx, ty = sy - sn * ny, tz = sz - sn * nz;
            const tl = Math.sqrt(tx * tx + ty * ty + tz * tz), kf = tl > 1e-12 ? Math.min(1, mu * C / tl) : 0;
            tx *= kf; ty *= kf; tz *= kf;
            // one impulse along the normal (push apart) and against the slip (friction)
            const lam = 1 / ws;
            const jx = nx * C - tx, jy = ny * C - ty, jz = nz * C - tz;
            x[3 * v] += jx * lam * wv; x[3 * v + 1] += jy * lam * wv; x[3 * v + 2] += jz * lam * wv;
            x[3 * a] -= jx * lam * wa * bu; x[3 * a + 1] -= jy * lam * wa * bu; x[3 * a + 2] -= jz * lam * wa * bu;
            x[3 * b] -= jx * lam * wb * bv; x[3 * b + 1] -= jy * lam * wb * bv; x[3 * b + 2] -= jz * lam * wb * bv;
            x[3 * c] -= jx * lam * wc * bw; x[3 * c + 1] -= jy * lam * wc * bw; x[3 * c + 2] -= jz * lam * wc * bw;
        }
    }

    solveSelf(h) {
        const x = this.x, w = this.w, P = this.pairs, D = this.pairRest;
        // Stacked sheets can start closer than the contact distance: ease it in, and part them at
        // no more than ~1.5 m/s, so they separate gently instead of popping.
        const ramp = Math.min(1, this.time / 0.6), maxPush = 1.5 * h;
        for (let k = 0; k < this.numPairs; k++) {
            const i = P[2 * k], j = P[2 * k + 1], wi = w[i], wj = w[j], ws = wi + wj;
            if (ws === 0) continue;
            const i3 = 3 * i, j3 = 3 * j;
            const dx = x[i3] - x[j3], dy = x[i3 + 1] - x[j3 + 1], dz = x[i3 + 2] - x[j3 + 2];
            const d2 = dx * dx + dy * dy + dz * dz, rd = D[k] * ramp;
            if (d2 >= rd * rd || d2 < 1e-14) continue;
            const d = Math.sqrt(d2), s = Math.min(rd - d, maxPush) / d / ws;
            x[i3] += dx * s * wi; x[i3 + 1] += dy * s * wi; x[i3 + 2] += dz * s * wi;
            x[j3] -= dx * s * wj; x[j3 + 1] -= dy * s * wj; x[j3 + 2] -= dz * s * wj;
        }
    }

    solveColliders() {
        const x = this.x, prev = this.prev, w = this.w, mu = this.p.friction;
        const th = this.p.thickness * Math.min(1, this.time / 0.3);
        const cols = this.colliders;
        for (let i = 0, n = this.n; i < n; i++) {
            if (w[i] === 0) continue;
            const j = 3 * i;
            // ground
            if (x[j + 1] < th) {
                const pen = th - x[j + 1];
                x[j + 1] = th;
                this.friction(j, 0, 1, 0, pen, mu);
            }
            for (let c = 0; c < cols.length; c++) {
                const col = cols[c];
                if (col.type === 'sphere') {
                    const dx = x[j] - col.c[0], dy = x[j + 1] - col.c[1], dz = x[j + 2] - col.c[2];
                    const R = col.r + th, d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 >= R * R || d2 < 1e-12) continue;
                    const d = Math.sqrt(d2), pen = R - d, nx = dx / d, ny = dy / d, nz = dz / d;
                    x[j] += nx * pen; x[j + 1] += ny * pen; x[j + 2] += nz * pen;
                    this.friction(j, nx, ny, nz, pen, mu);
                } else {
                    // capped cylinder along y (cylY) or z (cylZ)
                    const ax = col.type === 'cylY' ? 1 : 2, u = ax === 1 ? 0 : 0, w2 = ax === 1 ? 2 : 1;
                    const lo = (ax === 1 ? col.y0 : col.z0) + col.c[ax] - th, hi = (ax === 1 ? col.y1 : col.z1) + col.c[ax] + th;
                    const a = x[j + ax];
                    if (a <= lo || a >= hi) continue;
                    const du = x[j + u] - col.c[u], dw = x[j + w2] - col.c[w2];
                    const R = col.r + th, rad = Math.hypot(du, dw);
                    if (rad >= R) continue;
                    const side = R - rad, top = hi - a, bot = a - lo;
                    if (side <= top && side <= bot && rad > 1e-9) {
                        const nu = du / rad, nw = dw / rad;
                        x[j + u] += nu * side; x[j + w2] += nw * side;
                        const nrm = [0, 0, 0]; nrm[u] = nu; nrm[w2] = nw;
                        this.friction(j, nrm[0], nrm[1], nrm[2], side, mu);
                    } else if (top <= bot) {
                        x[j + ax] = hi;
                        const nrm = [0, 0, 0]; nrm[ax] = 1;
                        this.friction(j, nrm[0], nrm[1], nrm[2], top, mu);
                    } else {
                        x[j + ax] = lo;
                        const nrm = [0, 0, 0]; nrm[ax] = -1;
                        this.friction(j, nrm[0], nrm[1], nrm[2], bot, mu);
                    }
                }
            }
        }
    }

    // Coulomb-style position friction: cancel tangential travel this substep, up to mu × penetration
    friction(j, nx, ny, nz, pen, mu) {
        const x = this.x, p = this.prev;
        const dx = x[j] - p[j], dy = x[j + 1] - p[j + 1], dz = x[j + 2] - p[j + 2];
        const dn = dx * nx + dy * ny + dz * nz;
        const tx = dx - dn * nx, ty = dy - dn * ny, tz = dz - dn * nz;
        const tl = Math.sqrt(tx * tx + ty * ty + tz * tz);
        if (tl < 1e-12) return;
        const k = Math.min(1, mu * pen / tl);
        x[j] -= tx * k; x[j + 1] -= ty * k; x[j + 2] -= tz * k;
    }
}
