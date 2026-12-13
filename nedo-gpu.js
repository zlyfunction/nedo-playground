// NeDO on WebGPU: high-performance learned deformable optimizer running live in the browser.
//
// Optimizations matching the official NeDO WebGPU engine:
//   * shader-f16 half-precision 114K-parameter GNN with low-register 16x4 tiled kernels,
//     coalesced 32x4 CSR neighbor aggregation, 1-workgroup RMS finalize & scale head
//   * element-parallel cloth (stretch + dihedral bend) and Stable Neo-Hookean tet elasticity
//     computing each element once instead of 3-4x per vertex, followed by clean vertex gather
//   * dynamic 3-level clustered AABB BVH broadphase (refit_snapshot + multi-lane query_vt / query_ee)
//     with Morton-sorted primitives: 1-dispatch early-out when cached, never misses stretched faces
//   * swept-AABB early-out in separate VT / EE DAT truncation kernels
//   * split-step (mid-step) iteration budgeting so slow/mobile GPUs never stall the UI
//   * zero-copy GPU position buffer exposed directly to nedo-render.js (no per-frame mapAsync)

export async function loadPack(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  let buf = await res.arrayBuffer();
  const head = new Uint8Array(buf, 0, 2);
  if (head[0] === 0x1f && head[1] === 0x8b) {
    buf = await new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  }
  const len = new DataView(buf).getUint32(0, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, len)));
  const base = 4 + len;
  const arrays = {};
  for (const [name, [dtype, offset, length]] of Object.entries(meta.arrays)) {
    const Ctor = dtype === "f32" ? Float32Array : Uint32Array;
    arrays[name] = new Ctor(buf.slice(base + offset, base + offset + length * 4));
  }
  return { meta, arrays };
}

const WG = 64;
const DAT_WG = 128;
const QUERY_LANES = 4;

// IEEE-754 float32 -> float16 (round-to-nearest-even)
const _f32 = new Float32Array(1);
const _u32 = new Uint32Array(_f32.buffer);
function f32ToF16(val) {
  _f32[0] = val;
  const x = _u32[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 112;
  let mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000) >>> (1 - exp);
    if (mant & 0x1000) mant += 0x2000;
    return sign | (mant >>> 13);
  }
  if (exp === 143) return sign | (mant ? 0x7e00 : 0x7c00);
  if (exp > 30) return sign | 0x7bff; // clamp to max finite f16
  if (mant & 0x1000) {
    mant += 0x2000;
    if (mant & 0x800000) { mant = 0; exp++; if (exp > 30) return sign | 0x7bff; }
  }
  return sign | (exp << 10) | (mant >>> 13);
}

// 30-bit Morton code for spatial sorting of faces, edges, and surface vertices
function expandBits(v) {
  v = (v | (v << 16)) & 0x030000ff;
  v = (v | (v << 8)) & 0x0300f00f;
  v = (v | (v << 4)) & 0x030c30c3;
  v = (v | (v << 2)) & 0x09249249;
  return v >>> 0;
}
function morton3D(x, y, z) {
  const ix = Math.min(1023, Math.max(0, (x * 1023) | 0));
  const iy = Math.min(1023, Math.max(0, (y * 1023) | 0));
  const iz = Math.min(1023, Math.max(0, (z * 1023) | 0));
  return (expandBits(ix) << 2) | (expandBits(iy) << 1) | expandBits(iz);
}
function mortonOrder(count, getCenter, lo, invSpan) {
  const codes = new Uint32Array(count);
  const idx = new Uint32Array(count);
  for (let i = 0; i < count; i++) {
    const [cx, cy, cz] = getCenter(i);
    codes[i] = morton3D((cx - lo[0]) * invSpan[0], (cy - lo[1]) * invSpan[1], (cz - lo[2]) * invSpan[2]);
    idx[i] = i;
  }
  idx.sort((a, b) => codes[a] - codes[b]);
  return idx;
}

// Pack dense weight matrix [outCols, inCols] into block-32 vec2 pairs:
// for block in [0..outCols/32), k in [0..inCols), lane in [0..16):
//   pair = (W[block*32 + lane, k], W[block*32 + lane + 16, k])
function packDensePairs(arr, rows, cols) {
  const blocks = rows / 32;
  const out = new Float32Array(rows * cols);
  let dst = 0;
  for (let b = 0; b < blocks; b++) {
    const rBase = b * 32;
    for (let k = 0; k < cols; k++) {
      for (let lane = 0; lane < 16; lane++) {
        out[dst++] = arr[(rBase + lane) * cols + k];
        out[dst++] = arr[(rBase + lane + 16) * cols + k];
      }
    }
  }
  return out;
}

// ------------------------------------------------------------------------------------------ WGSL
function collidersWGSL(colliders) {
  const v = (a) => `vec3f(${a.map((x) => Number(x).toFixed(6)).join(",")})`;
  let code = "";
  colliders.forEach((c, s) => {
    let call;
    if (c.type === "plane") call = `plane_query(p, ${v(c.c)}, ${v(c.n)})`;
    else if (c.type === "sphere") call = `sphere_query(p, ${v(c.c)}, ${c.r.toFixed(6)})`;
    else if (c.type === "cylY") call = `cyl_query(p, ${v(c.c)}, vec3f(0.0, 1.0, 0.0), ${c.r.toFixed(6)}, ${c.y0.toFixed(6)}, ${c.y1.toFixed(6)})`;
    else if (c.type === "cylZ") call = `cyl_query(p, ${v(c.c)}, vec3f(0.0, 0.0, 1.0), ${c.r.toFixed(6)}, ${(c.c[2] + c.z0).toFixed(6)}, ${(c.c[2] + c.z1).toFixed(6)})`;
    else throw new Error(`unknown collider ${c.type}`);
    code += `  if (s == ${s}u) { return ${call}; }\n`;
  });
  return `
fn plane_query(p: vec3f, c: vec3f, n_in: vec3f) -> BodyHit {
  let n = normalize(n_in);
  return BodyHit(p - dot(p - c, n) * n, n);
}
fn sphere_query(p: vec3f, c: vec3f, r: f32) -> BodyHit {
  let d = p - c; let l = length(d);
  var n = vec3f(0.0, 1.0, 0.0);
  if (l > 1e-9) { n = d / l; }
  return BodyHit(c + r * n, n);
}
fn cyl_query(p: vec3f, c: vec3f, axis: vec3f, r: f32, a0: f32, a1: f32) -> BodyHit {
  let h = dot(p, axis);
  let rel = (p - c) - dot(p - c, axis) * axis;
  let rl = length(rel);
  var rd = vec3f(1.0, 0.0, 0.0);
  if (abs(axis.x) > 0.5) { rd = vec3f(0.0, 0.0, 1.0); }
  if (rl > 1e-9) { rd = rel / rl; }
  let foot = c - dot(c, axis) * axis;
  if (rl < r && h > a0 && h < a1) {
    let ds = r - rl; let dlo = h - a0; let dhi = a1 - h;
    if (ds < min(dlo, dhi)) { return BodyHit(p + ds * rd, rd); }
    if (dlo < dhi) { return BodyHit(p - dlo * axis, -axis); }
    return BodyHit(p + dhi * axis, axis);
  }
  let q = foot + clamp(h, a0, a1) * axis + min(rl, r) * rd;
  let d = p - q; let l = length(d);
  if (l > 1e-9) { return BodyHit(q, d / l); }
  return BodyHit(q, rd);
}
fn body_query(p: vec3f, s: u32) -> BodyHit {
${code}  return BodyHit(p - vec3f(0.0, 1e8, 0.0), vec3f(0.0, 1.0, 0.0));
}
`;
}

function shaderSource(L) {
  const C = (name, value) => `const ${name} = ${Number.isInteger(value) ? `${value}u` : value};\n`;
  let consts = "";
  for (const [k, v] of Object.entries(L.u)) consts += C(k, v);
  for (const [k, v] of Object.entries(L.f)) consts += `const ${k} = ${Number(v).toExponential(9)};\n`;
  const f16Header = L.useF16 ? "enable f16;\nalias NetFloat = f16;\n" : "alias NetFloat = f32;\n";

  return /* wgsl */ `${f16Header}
${consts}
const FLT_TINY: f32 = 1.17549435e-38;
const INV_SQRT2: f32 = 0.7071067811865475;
const VERTICES_PER_TILE: u32 = 16u;
const QUERY_LANES: u32 = ${QUERY_LANES}u;

struct Params {
  vel_scale: f32,      // dt * exp(-damping * dt)
  pull_stiffness: f32, // spring stiffness [N/m]
  pull_on: f32,
  pull_step: f32,      // max pull target movement per step [m]
  pull_target: vec4f,  // xyz = pointer goal, w = mass damping rate
  damp_params: vec4f,  // x = relDamping, y = sleepSpeed, z = sleepFactor, w = pad
};

struct Bounds {
  lo: vec3f,
  _p0: f32,
  hi: vec3f,
  _p1: f32,
};

@group(0) @binding(0) var<storage, read> ST: array<u32>;
@group(0) @binding(1) var<storage, read> WT: array<vec2<NetFloat>>;
@group(0) @binding(2) var<storage, read_write> D: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> HB: array<NetFloat>;
@group(0) @binding(4) var<storage, read_write> AT: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> PL: array<u32>;
@group(0) @binding(6) var<uniform> P: Params;
@group(0) @binding(7) var<storage, read_write> BVH: array<Bounds>;
@group(1) @binding(0) var<storage, read_write> IND: array<u32>;

fn sf(i: u32) -> f32 { return bitcast<f32>(ST[i]); }
fn rest(i: u32) -> vec3f { return vec3f(sf(S_REST + 3u * i), sf(S_REST + 3u * i + 1u), sf(S_REST + 3u * i + 2u)); }
fn pinned(i: u32) -> bool { return ST[S_PIN + i] != 0u; }
fn mass(i: u32) -> f32 { return sf(S_MASS + i); }
fn cand(i: u32) -> vec3f { return D[D_CAND + i].xyz; }
fn xpos(i: u32) -> vec3f { return D[D_X + i].xyz; }
fn safe_tanh(x: f32) -> f32 { return tanh(clamp(x, -15.0, 15.0)); }
fn silu(x: f32) -> f32 { return x / (1.0 + exp(-clamp(x, -80.0, 80.0))); }
fn lensq(v: vec3f) -> f32 { return dot(v, v); }
fn maxc(v: vec3f) -> f32 { return max(v.x, max(v.y, v.z)); }

fn weight(i: u32) -> f32 { return f32(WT[i / 2u][i % 2u]); }
fn densePair(matrix: u32, inputs: u32, block: u32, k: u32, lane: u32) -> vec2<f32> {
  return vec2<f32>(WT[matrix / 2u + (block * inputs + k) * 16u + lane]);
}

// fixed-point accumulation of contact gradients (safe against overflow: max load ~2 N)
fn add_grad(i: u32, g: vec3f) {
  let q = clamp(g * CG_SCALE, vec3f(-1.5e9), vec3f(1.5e9));
  atomicAdd(&AT[A_CG + 3u * i], bitcast<u32>(i32(q.x)));
  atomicAdd(&AT[A_CG + 3u * i + 1u], bitcast<u32>(i32(q.y)));
  atomicAdd(&AT[A_CG + 3u * i + 2u], bitcast<u32>(i32(q.z)));
}

// ------------------------------------------------------------------------------ geometry
struct Closest { p: vec3f, bary: vec3f };
fn triangle_closest_point(a: vec3f, b: vec3f, c: vec3f, p: vec3f) -> Closest {
  let ab = b - a; let ac = c - a;
  let normal = cross(ab, ac);
  let area_sq = lensq(normal);
  if (area_sq > 0.0) {
    let v = dot(cross(p - a, ac), normal) / area_sq;
    let w = dot(cross(ab, p - a), normal) / area_sq;
    let u = 1.0 - v - w;
    if (min(u, min(v, w)) >= 0.0) { return Closest(a + v * ab + w * ac, vec3f(u, v, w)); }
  }
  var verts = array<vec3f, 3>(a, b, c);
  var closest = a; var bary = vec3f(1.0, 0.0, 0.0); var best = lensq(p - a);
  for (var i = 0u; i < 3u; i++) {
    let j = (i + 1u) % 3u;
    let edge = verts[j] - verts[i];
    let l2 = lensq(edge);
    if (l2 > 0.0) {
      let t = clamp(dot(p - verts[i], edge) / l2, 0.0, 1.0);
      let q = verts[i] + t * edge;
      let d = lensq(p - q);
      if (d < best) {
        best = d; closest = q; bary = vec3f(0.0);
        bary[i] = 1.0 - t; bary[j] = t;
      }
    }
  }
  return Closest(closest, bary);
}

fn closest_point_edge_edge(p1: vec3f, q1: vec3f, p2: vec3f, q2: vec3f, epsilon: f32) -> vec2f {
  let d1 = q1 - p1; let d2 = q2 - p2; let r = p1 - p2;
  let a = dot(d1, d1); let e = dot(d2, d2); let f = dot(d2, r);
  var s = 0.0; var t = 0.0;
  let degen1 = a <= epsilon; let degen2 = e <= epsilon;
  if (degen1 && degen2) {
  } else if (degen1) {
    t = clamp(f / e, 0.0, 1.0);
  } else if (degen2) {
    s = clamp(-dot(d1, r) / a, 0.0, 1.0);
  } else {
    let c = dot(d1, r); let b = dot(d1, d2);
    let denom = a * e - b * b;
    var s_init = 0.0;
    if (denom > 0.0) { s_init = clamp((b * f - c * e) / denom, 0.0, 1.0); }
    let t_init = (b * s_init + f) / e;
    if (t_init < 0.0) { s = clamp(-c / a, 0.0, 1.0); }
    else if (t_init > 1.0) { s = clamp((b - c) / a, 0.0, 1.0); t = 1.0; }
    else { s = s_init; t = t_init; }
  }
  return vec2f(s, t);
}

fn separation_eps(scale: f32) -> f32 { return max(1.0e-6, 4.0 * 1.1920929e-7 * scale); }

// ------------------------------------------------------------------------------ energies
struct BodyHit { p: vec3f, n: vec3f };
${collidersWGSL(L.colliders)}

fn contact_load(distance: f32, radius: f32, stiffness: f32) -> f32 {
  let pen = max(radius - distance, 0.0);
  return stiffness * (pen / radius) * pen;
}

fn friction_grad(relative: vec3f, normal: vec3f, load: f32, epsilon: f32) -> vec3f {
  let tangent = relative - dot(relative, normal) * normal;
  let distance = length(tangent);
  let ratio = min(distance / epsilon, 1.0);
  var derivative = load;
  if (distance < epsilon) { derivative = load * ratio * (2.0 - ratio); }
  var g = vec3f(0.0);
  if (distance > 0.0) {
    g = derivative * (tangent / distance);
    g -= dot(g, normal) * normal;
  }
  return g;
}

fn atan2_robust(y: f32, x: f32) -> f32 {
  if (x > 0.0) { return atan(y / x); }
  if (x < 0.0) { return atan(y / x) + select(-3.14159265358979, 3.14159265358979, y >= 0.0); }
  return select(-1.5707963267949, 1.5707963267949, y >= 0.0);
}

fn normal_derivative(normal: vec3f, len: f32, g: vec3f) -> vec3f { return (g - normal * dot(normal, g)) / len; }

// Element-parallel cloth elasticity (1 thread per face or hinge -> 3-4x less work than vertex-looping)
@compute @workgroup_size(${WG})
fn shell_elasticity(@builtin(global_invocation_id) gid: vec3u) {
  let el = gid.x;
  if (el >= NF + NH) { return; }
  let dst = D_CORNER + el * 4u;
  if (el < NF) {
    let fi = ST[S_FACES + 3u * el]; let fj = ST[S_FACES + 3u * el + 1u]; let fk = ST[S_FACES + 3u * el + 2u];
    let xi = cand(fi);
    let a = cand(fj) - xi; let b = cand(fk) - xi;
    let dm00 = sf(S_DM + 4u * el); let dm01 = sf(S_DM + 4u * el + 1u);
    let dm10 = sf(S_DM + 4u * el + 2u); let dm11 = sf(S_DM + 4u * el + 3u);
    let area = sf(S_AREA + el);
    let f0 = a * dm00 + b * dm10; let f1 = a * dm01 + b * dm11;
    let cr = cross(f0, f1);
    let det = dot(cr, cr);
    let ratio = sqrt(max(det, 1e-20));
    var deriv = (BULK * (ratio - 1.0) - MU) / (2.0 * ratio);
    if (det < 1e-20) { deriv = SLOPE; }
    let p0 = area * (MU * f0 + 2.0 * deriv * cross(f1, cr));
    let p1 = area * (MU * f1 + 2.0 * deriv * cross(cr, f0));
    let g1 = p0 * dm00 + p1 * dm01;
    let g2 = p0 * dm10 + p1 * dm11;
    D[dst] = vec4f(-g1 - g2, 0.0);
    D[dst + 1u] = vec4f(g1, 0.0);
    D[dst + 2u] = vec4f(g2, 0.0);
    return;
  }
  let h = el - NF;
  let x0 = cand(ST[S_HINGES + 4u * h]); let x1 = cand(ST[S_HINGES + 4u * h + 1u]);
  let x2 = cand(ST[S_HINGES + 4u * h + 2u]); let x3 = cand(ST[S_HINGES + 4u * h + 3u]);
  let weight = sf(S_BENDW + h);
  let a = x2 - x0; let b = x3 - x0; let c = x3 - x1; let d = x2 - x1;
  let first = cross(a, b); let second = cross(c, d); let edge = x3 - x2;
  let al = length(first); let bl = length(second); let elen = length(edge);
  if (al < 1e-6 || bl < 1e-6 || elen < 1e-6) {
    D[dst] = vec4f(0.0); D[dst + 1u] = vec4f(0.0); D[dst + 2u] = vec4f(0.0); D[dst + 3u] = vec4f(0.0);
    return;
  }
  let n1 = first / al; let n2 = second / bl; let tangent = edge / elen;
  let cr = cross(n1, n2);
  let cosine = dot(n1, n2); let sine = dot(tangent, cr);
  let angle = atan2_robust(sine, cosine);
  let scale = weight * angle / (cosine * cosine + sine * sine);
  let dc = -sine * scale; let ds = cosine * scale;
  let g1 = normal_derivative(n1, al, dc * n2 + ds * cross(n2, tangent));
  let g2 = normal_derivative(n2, bl, dc * n1 + ds * cross(tangent, n1));
  let ge = normal_derivative(tangent, elen, ds * cr);
  let ga = cross(b, g1); let gb = cross(g1, a); let gc = cross(d, g2); let gd = cross(g2, c);
  D[dst] = vec4f(-ga - gb, 0.0);
  D[dst + 1u] = vec4f(-gc - gd, 0.0);
  D[dst + 2u] = vec4f(ga + gd - ge, 0.0);
  D[dst + 3u] = vec4f(gb + gc + ge, 0.0);
}

// Element-parallel Stable Neo-Hookean tet elasticity (1 thread per tet -> 4x less work)
@compute @workgroup_size(${WG})
fn tet_elasticity(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  if (t >= NTET) { return; }
  let i = ST[S_TETS + 4u * t]; let j = ST[S_TETS + 4u * t + 1u];
  let k = ST[S_TETS + 4u * t + 2u]; let l = ST[S_TETS + 4u * t + 3u];
  let xi = cand(i);
  let e0 = cand(j) - xi; let e1 = cand(k) - xi; let e2 = cand(l) - xi;
  let base = S_TETDM + 9u * t;
  let dm0 = sf(base); let dm1 = sf(base + 1u); let dm2 = sf(base + 2u);
  let dm3 = sf(base + 3u); let dm4 = sf(base + 4u); let dm5 = sf(base + 5u);
  let dm6 = sf(base + 6u); let dm7 = sf(base + 7u); let dm8 = sf(base + 8u);
  let f0 = e0 * dm0 + e1 * dm3 + e2 * dm6;
  let f1 = e0 * dm1 + e1 * dm4 + e2 * dm7;
  let f2 = e0 * dm2 + e1 * dm5 + e2 * dm8;
  let c0 = cross(f1, f2); let c1 = cross(f2, f0); let c2 = cross(f0, f1);
  let pressure = LAM * (dot(f0, c0) - 1.0 - MU / LAM);
  let vol = sf(S_TETVOL + t);
  let p0 = MU * f0 + pressure * c0; let p1 = MU * f1 + pressure * c1; let p2 = MU * f2 + pressure * c2;
  let gj = vol * (p0 * dm0 + p1 * dm1 + p2 * dm2);
  let gk = vol * (p0 * dm3 + p1 * dm4 + p2 * dm5);
  let gl = vol * (p0 * dm6 + p1 * dm7 + p2 * dm8);
  let dst = D_CORNER + t * 4u;
  D[dst] = vec4f(-(gj + gk + gl), 0.0);
  D[dst + 1u] = vec4f(gj, 0.0);
  D[dst + 2u] = vec4f(gk, 0.0);
  D[dst + 3u] = vec4f(gl, 0.0);
}

// ------------------------------------------------------------------------------ step start
@compute @workgroup_size(${WG})
fn predict(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i == 0u) {
    atomicStore(&AT[A_ROUND], 1u); // predictor active
    if (P.pull_on > 0.5) {
      let t = D[D_SCAL + 4u].xyz;
      let d = P.pull_target.xyz - t;
      let len = length(d);
      if (len > 0.0) { D[D_SCAL + 4u] = vec4f(t + d * min(1.0, P.pull_step / len), 0.0); }
    }
  }
  if (i >= NV) { return; }
  let x = xpos(i); let v = D[D_V + i].xyz; let vp = D[D_VP + i].xyz;
  var inert = x + P.vel_scale * v;
  let gstep = GRAVITY * DT * DT;
  var tgt = inert;
  let dy = clamp((vp.y - v.y) * DT, 0.0, gstep);
  tgt.y -= dy;
  if (pinned(i)) { inert = x; tgt = x; }
  D[D_INERT + i] = vec4f(inert, 0.0);
  D[D_TARGET + i] = vec4f(tgt, 0.0);
  D[D_CAND + i] = vec4f(x, 0.0);
  D[D_DISP + i] = vec4f(tgt - x, 0.0);
  atomicStore(&AT[A_FRAC + i], bitcast<u32>(1.0));
  for (var s = 0u; s < NC; s++) {
    let hit = body_query(x, s);
    D[D_BODY + 2u * (i * NC + s)] = vec4f(hit.p, 0.0);
    D[D_BODY + 2u * (i * NC + s) + 1u] = vec4f(hit.n, 0.0);
  }
}

@compute @workgroup_size(${WG})
fn pred_init(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= NV) { return; }
  D[D_DISP + i] = vec4f(D[D_TARGET + i].xyz - cand(i), 0.0);
  atomicStore(&AT[A_FRAC + i], bitcast<u32>(1.0));
}

// ------------------------------------------------------------------------------ self-contact
fn scatter_contact(sep: vec3f, ids: vec4u, w: vec4f, radius: f32, stiffness: f32, friction: f32) {
  let distance = length(sep);
  if (!(distance < radius)) { return; }
  var load = contact_load(distance, radius, stiffness);
  var normal = vec3f(0.0);
  if (distance > 0.0) { normal = sep / distance; } else { load = 0.0; }
  var relative = vec3f(0.0);
  for (var k = 0u; k < 4u; k++) { relative += w[k] * (cand(ids[k]) - xpos(ids[k])); }
  let slip = friction_grad(relative, normal, friction * load, FRICTION_EPS);
  let force = -load * normal + slip;
  for (var k = 0u; k < 4u; k++) { add_grad(ids[k], w[k] * force); }
}

@compute @workgroup_size(${DAT_WG})
fn contact_vt(@builtin(global_invocation_id) gid: vec3u) {
  let nvt = min(atomicLoad(&AT[A_VTCOUNT]), CAP_VT);
  let k = gid.x;
  if (k >= nvt) { return; }
  let v = PL[P_VT + 2u * k]; let f = PL[P_VT + 2u * k + 1u];
  let ids = vec4u(v, ST[S_FACES + 3u * f], ST[S_FACES + 3u * f + 1u], ST[S_FACES + 3u * f + 2u]);
  let p = cand(ids.x); let a = cand(ids.y); let b = cand(ids.z); let c = cand(ids.w);
  let lo = min(a, min(b, c)); let hi = max(a, max(b, c));
  let gap = max(max(lo - p, p - hi), vec3f(0.0));
  if (dot(gap, gap) > CLOTH_RADIUS * CLOTH_RADIUS) { return; }
  let cl = triangle_closest_point(a, b, c, p);
  scatter_contact(p - cl.p, ids, vec4f(1.0, -cl.bary.x, -cl.bary.y, -cl.bary.z), CLOTH_RADIUS, CLOTH_K, CLOTH_FRICTION);
}

@compute @workgroup_size(${DAT_WG})
fn contact_ee(@builtin(global_invocation_id) gid: vec3u) {
  let nee = min(atomicLoad(&AT[A_EECOUNT]), CAP_EE);
  let k = gid.x;
  if (k >= nee) { return; }
  let ea = PL[P_EE + 2u * k]; let eb = PL[P_EE + 2u * k + 1u];
  let ids = vec4u(ST[S_EDGES + 2u * ea], ST[S_EDGES + 2u * ea + 1u], ST[S_EDGES + 2u * eb], ST[S_EDGES + 2u * eb + 1u]);
  let a = cand(ids.x); let b = cand(ids.y); let c = cand(ids.z); let d = cand(ids.w);
  let gap = max(max(min(a, b) - max(c, d), min(c, d) - max(a, b)), vec3f(0.0));
  if (dot(gap, gap) > CLOTH_RADIUS * CLOTH_RADIUS) { return; }
  let st = closest_point_edge_edge(a, b, c, d, EDGE_EPS);
  let sep = (a + st.x * (b - a)) - (c + st.y * (d - c));
  scatter_contact(sep, ids, vec4f(1.0 - st.x, st.x, st.y - 1.0, -st.y), CLOTH_RADIUS, CLOTH_K, CLOTH_FRICTION);
}

var<workgroup> rmsScratch: array<f32, ${WG}>;

// Gather precomputed elastic corner gradients + vertex energies + peak-scaled partial RMS
@compute @workgroup_size(${WG})
fn vertex_grad(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid: vec3u,
               @builtin(workgroup_id) wid: vec3u) {
  let i = gid.x;
  var g = vec3f(0.0);
  if (i < NV) {
    let x = cand(i); let x0 = xpos(i); let m = mass(i);
    g = m * (x - D[D_INERT + i].xyz) / (DT * DT);
    if (P.pull_target.w > 0.0) {
      g += (m * P.pull_target.w / DT) * (x - x0);
    }
    g.y += GRAVITY * m;
    for (var s = 0u; s < NC; s++) {
      let bp = D[D_BODY + 2u * (i * NC + s)].xyz; let bn = D[D_BODY + 2u * (i * NC + s) + 1u].xyz;
      let load = contact_load(dot(x - bp, bn), BODY_RADIUS, BODY_K);
      if (load > 0.0) {
        g -= load * bn;
        g += friction_grad(x - x0, bn, BODY_FRICTION * load, FRICTION_EPS);
      }
    }
    let e0 = ST[S_INCEPTR + i]; let e1 = ST[S_INCEPTR + i + 1u];
    for (var e = e0; e < e1; e++) {
      g += D[D_CORNER + ST[S_INCE + e]].xyz;
    }
    if (!IS_TET) {
      let h0 = ST[S_INCHPTR + i]; let h1 = ST[S_INCHPTR + i + 1u];
      for (var h = h0; h < h1; h++) {
        g += D[D_CORNER + NF * 4u + ST[S_INCH + h]].xyz;
      }
    }
    let cx = bitcast<i32>(atomicExchange(&AT[A_CG + 3u * i], 0u));
    let cy = bitcast<i32>(atomicExchange(&AT[A_CG + 3u * i + 1u], 0u));
    let cz = bitcast<i32>(atomicExchange(&AT[A_CG + 3u * i + 2u], 0u));
    g += vec3f(f32(cx), f32(cy), f32(cz)) / CG_SCALE;
    let pw = D[D_PULL + i];
    if (P.pull_on > 0.5 && pw.w > 0.0) {
      let pull_pt = D[D_SCAL + 4u].xyz + pw.xyz;
      let pull_diff = pull_pt - x;
      let pull_dist = length(pull_diff);
      let max_disp = select(0.22, 0.35, IS_TET);
      let cap_scale = select(1.0, max_disp / pull_dist, pull_dist > max_disp);
      g -= (P.pull_stiffness * pw.w * cap_scale) * pull_diff;
    }
    if (pinned(i)) { g = vec3f(0.0); }
    D[D_GRAD + i] = vec4f(g, 0.0);
  }
  rmsScratch[lid.x] = max(abs(g.x), max(abs(g.y), abs(g.z)));
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s >>= 1u) {
    if (lid.x < s) { rmsScratch[lid.x] = max(rmsScratch[lid.x], rmsScratch[lid.x + s]); }
    workgroupBarrier();
  }
  let peak = workgroupUniformLoad(&rmsScratch[0]);
  let scaled = g / max(peak, FLT_TINY);
  rmsScratch[lid.x] = dot(scaled, scaled);
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s >>= 1u) {
    if (lid.x < s) { rmsScratch[lid.x] += rmsScratch[lid.x + s]; }
    workgroupBarrier();
  }
  if (lid.x == 0u) { D[D_PART + wid.x] = vec4f(peak, rmsScratch[0], 0.0, 0.0); }
}

@compute @workgroup_size(${WG})
fn rms_finalize(@builtin(local_invocation_index) lane: u32) {
  var localPeak = 0.0;
  for (var g = lane; g < NWG_V; g += ${WG}u) { localPeak = max(localPeak, D[D_PART + g].x); }
  rmsScratch[lane] = localPeak;
  workgroupBarrier();
  for (var k = ${WG / 2}u; k > 0u; k >>= 1u) {
    if (lane < k) { rmsScratch[lane] = max(rmsScratch[lane], rmsScratch[lane + k]); }
    workgroupBarrier();
  }
  let peak = workgroupUniformLoad(&rmsScratch[0]);
  var sum = 0.0;
  for (var g = lane; g < NWG_V; g += ${WG}u) {
    let p = D[D_PART + g];
    let ratio = p.x / max(peak, FLT_TINY);
    sum += p.y * ratio * ratio;
  }
  rmsScratch[lane] = sum;
  workgroupBarrier();
  for (var k = ${WG / 2}u; k > 0u; k >>= 1u) {
    if (lane < k) { rmsScratch[lane] += rmsScratch[lane + k]; }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let meanSq = rmsScratch[0] / f32(FREE_COUNT);
    var sc = D[D_SCAL];
    sc.x = max(peak * sqrt(max(meanSq, FLT_TINY)), FLT_TINY);
    D[D_SCAL] = sc;
  }
}

// ------------------------------------------------------------------------------ network (f16-accelerated)
var<workgroup> activations: array<vec4<NetFloat>, 384>; // 4 rows x 96 channels
var<workgroup> hiddenTile: array<vec4<NetFloat>, 384>;  // 4 rows x 96 channels
var<workgroup> partial: array<vec4<f32>, 96>;           // 4 rows x 16 lanes (also 96 pool channels)
var<workgroup> features: array<vec4<NetFloat>, 36>;     // 4 rows x 9 features

fn projectPair(row: u32, lane: u32, matrix: u32, bias: u32, block: u32) -> array<vec4<NetFloat>, 2> {
  let channel = block * 32u + lane;
  var lo = vec4<f32>(weight(bias + channel));
  var hi = vec4<f32>(weight(bias + channel + 16u));
  for (var k = 0u; k < 96u; k++) {
    let x = vec4<f32>(activations[row * 96u + k]);
    let w = densePair(matrix, 96u, block, k, lane);
    lo = fma(x, vec4<f32>(w.x), lo);
    hi = fma(x, vec4<f32>(w.y), hi);
  }
  return array<vec4<NetFloat>, 2>(vec4<NetFloat>(lo), vec4<NetFloat>(hi));
}

fn channelMean(sum: vec4<f32>, row: u32, lane: u32) -> vec4<f32> {
  let base = row * 16u;
  partial[base + lane] = sum;
  workgroupBarrier();
  for (var stride = 8u; stride >= 2u; stride /= 2u) {
    if (lane < stride) { partial[base + lane] += partial[base + lane + stride]; }
    workgroupBarrier();
  }
  let mean = (partial[base] + partial[base + 1u]) / 96.0;
  workgroupBarrier();
  return mean;
}

fn normalize_tile(hidden: array<vec4<NetFloat>, 6>, row: u32, lane: u32, scale: u32, bias: u32, valid: vec4<bool>) {
  var h: array<vec4<f32>, 6>;
  for (var r = 0u; r < 6u; r++) { h[r] = vec4<f32>(hidden[r]); }
  let mean = channelMean(h[0] + h[1] + h[2] + h[3] + h[4] + h[5], row, lane);
  var variance = vec4<f32>(0.0);
  for (var r = 0u; r < 6u; r++) {
    let d = h[r] - mean;
    variance = fma(d, d, variance);
  }
  let invStd = inverseSqrt(channelMean(variance, row, lane) + 1.0e-5);
  for (var r = 0u; r < 6u; r++) {
    let channel = r * 16u + lane;
    let result = (h[r] - mean) * invStd * weight(scale + channel) + weight(bias + channel);
    activations[row * 96u + channel] = vec4<NetFloat>(select(vec4<f32>(0.0), result, valid));
  }
  workgroupBarrier();
}

fn gelu4(input: vec4<NetFloat>) -> vec4<NetFloat> {
  let x = vec4<f32>(input);
  let z = x * INV_SQRT2;
  let a = abs(z);
  let t = 1.0 / (1.0 + 0.3275911 * a);
  let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  let erf = select(1.0 - poly * exp(-a * a), vec4<f32>(1.0), a >= vec4<f32>(6.0));
  return vec4<NetFloat>(0.5 * x * (1.0 + select(-erf, erf, z >= vec4<f32>(0.0))));
}

@compute @workgroup_size(16, 4)
fn nn_encode_norm1(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lane = lid.x;
  let row = lid.y;
  let vertex = group.x * VERTICES_PER_TILE + row * 4u;
  let valid = vertex + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(NV);
  if (lane < 9u) {
    let axis = lane % 3u;
    let rms = D[D_SCAL].x;
    let ls = D[D_SCAL + 1u].xyz;
    let divisor = select(max(exp(ls[axis]), FLT_TINY), rms, lane < 6u);
    var feat = vec4<f32>(0.0);
    for (var v = 0u; v < 4u; v++) {
      if (valid[v]) {
        let vid = vertex + v;
        if (lane < 3u) { feat[v] = D[D_GRAD + vid][axis]; }
        else if (!pinned(vid)) {
          if (lane < 6u) { feat[v] = D[D_LG + vid][axis]; }
          else { feat[v] = D[D_LU + vid][axis]; }
        }
      }
    }
    let normalized = clamp((feat / divisor) * 0.1, vec4<f32>(-10.0), vec4<f32>(10.0));
    features[row * 9u + lane] = vec4<NetFloat>(10.0 * tanh(normalized));
  }
  workgroupBarrier();

  for (var block = 0u; block < 3u; block++) {
    let channel = block * 32u + lane;
    var lo = vec4<f32>(weight(W_ENC0B + channel));
    var hi = vec4<f32>(weight(W_ENC0B + channel + 16u));
    for (var k = 0u; k < 9u; k++) {
      let x = vec4<f32>(features[row * 9u + k]);
      let w = densePair(W_ENC0W, 9u, block, k, lane);
      lo = fma(x, vec4<f32>(w.x), lo);
      hi = fma(x, vec4<f32>(w.y), hi);
    }
    let alo = vec4<f32>(vec4<NetFloat>(lo));
    let ahi = vec4<f32>(vec4<NetFloat>(hi));
    activations[row * 96u + channel] = vec4<NetFloat>(alo / (1.0 + exp(-clamp(alo, vec4<f32>(-80.0), vec4<f32>(80.0)))));
    activations[row * 96u + channel + 16u] = vec4<NetFloat>(ahi / (1.0 + exp(-clamp(ahi, vec4<f32>(-80.0), vec4<f32>(80.0)))));
  }
  workgroupBarrier();

  var h: array<vec4<NetFloat>, 6>;
  for (var block = 0u; block < 3u; block++) {
    let p = projectPair(row, lane, W_ENC2W, W_ENC2B, block);
    h[block * 2u] = p[0];
    h[block * 2u + 1u] = p[1];
  }
  for (var r = 0u; r < 6u; r++) {
    let channel = r * 16u + lane;
    for (var v = 0u; v < 4u; v++) {
      if (valid[v]) { HB[H_H0 + (vertex + v) * 96u + channel] = h[r][v]; }
    }
  }
  workgroupBarrier();
  normalize_tile(h, row, lane, W_N1W, W_N1B, valid);
  for (var r = 0u; r < 6u; r++) {
    let channel = r * 16u + lane;
    let outVal = activations[row * 96u + channel];
    for (var v = 0u; v < 4u; v++) {
      if (valid[v]) { HB[H_N1 + (vertex + v) * 96u + channel] = outVal[v]; }
    }
  }
}

// 32 lanes x 3 channels = 96 channels, 4 vertices/workgroup -> 100% coalesced 128B loads
@compute @workgroup_size(32, 4)
fn nn_csr_mean(@builtin(workgroup_id) wgid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let v = wgid.x * 4u + lid.y;
  if (v >= NV) { return; }
  let tx = lid.x;
  let begin = ST[S_GRAPHPTR + v];
  let end = ST[S_GRAPHPTR + v + 1u];
  var s0 = 0.0; var s1 = 0.0; var s2 = 0.0;
  for (var e = begin; e < end; e++) {
    let base = H_N1 + ST[S_GRAPH + e] * 96u + tx;
    s0 += f32(HB[base]);
    s1 += f32(HB[base + 32u]);
    s2 += f32(HB[base + 64u]);
  }
  let invDeg = 1.0 / f32(max(end - begin, 1u));
  let outBase = H_MEAN + v * 96u + tx;
  HB[outBase] = NetFloat(s0 * invDeg);
  HB[outBase + 32u] = NetFloat(s1 * invDeg);
  HB[outBase + 64u] = NetFloat(s2 * invDeg);
}

@compute @workgroup_size(16, 4)
fn nn_block_and_heads(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lane = lid.x;
  let row = lid.y;
  let vertex = group.x * VERTICES_PER_TILE + row * 4u;
  let valid = vertex + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(NV);
  var h: array<vec4<NetFloat>, 6>;
  for (var r = 0u; r < 6u; r++) {
    let channel = r * 16u + lane;
    var input = vec4<NetFloat>(0.0);
    var residual = vec4<NetFloat>(0.0);
    for (var v = 0u; v < 4u; v++) {
      if (valid[v]) {
        let i = (vertex + v) * 96u + channel;
        input[v] = HB[H_MEAN + i];
        residual[v] = HB[H_H0 + i];
      }
    }
    activations[row * 96u + channel] = input;
    h[r] = residual;
  }
  workgroupBarrier();

  // 1. x = h0 + projection(mean)
  for (var block = 0u; block < 3u; block++) {
    let p = projectPair(row, lane, W_PROJW, W_PROJB, block);
    h[block * 2u] += p[0];
    h[block * 2u + 1u] += p[1];
  }
  workgroupBarrier();

  // 2. y = norm2(x) -> activations
  normalize_tile(h, row, lane, W_N2W, W_N2B, valid);

  // 3. x += W_m2 gelu(W_m0 y + b_m0) + b_m2 over four 96-wide tiles
  var mlp: array<vec4<f32>, 6>;
  for (var r = 0u; r < 6u; r++) { mlp[r] = vec4<f32>(weight(W_M2B + r * 16u + lane)); }
  for (var tile = 0u; tile < 4u; tile++) {
    for (var part = 0u; part < 3u; part++) {
      let p = projectPair(row, lane, W_M0W, W_M0B, tile * 3u + part);
      hiddenTile[row * 96u + part * 32u + lane] = gelu4(p[0]);
      hiddenTile[row * 96u + part * 32u + lane + 16u] = gelu4(p[1]);
    }
    workgroupBarrier();
    for (var b = 0u; b < 3u; b++) {
      var lo = mlp[b * 2u];
      var hi = mlp[b * 2u + 1u];
      for (var k = 0u; k < 96u; k++) {
        let x = vec4<f32>(hiddenTile[row * 96u + k]);
        let w = densePair(W_M2W, 384u, b, tile * 96u + k, lane);
        lo = fma(x, vec4<f32>(w.x), lo);
        hi = fma(x, vec4<f32>(w.y), hi);
      }
      mlp[b * 2u] = lo;
      mlp[b * 2u + 1u] = hi;
    }
    workgroupBarrier();
  }
  for (var r = 0u; r < 6u; r++) { h[r] += vec4<NetFloat>(mlp[r]); }

  // 4. hn = output_norm(x) -> activations; accumulate per-workgroup pool sum
  normalize_tile(h, row, lane, W_ONW, W_ONB, valid);
  if (row == 0u) {
    let poolBase = D_POOL + group.x * 24u;
    for (var r = 0u; r < 6u; r++) {
      let channel = r * 16u + lane;
      var sum = 0.0;
      for (var i = 0u; i < 4u; i++) {
        let x = vec4<f32>(activations[i * 96u + channel]);
        sum += x.x + x.y + x.z + x.w;
      }
      // Pack into D_POOL (24 vec4f = 96 f32 per tile)
      partial[r * 16u + lane] = vec4<f32>(sum, 0.0, 0.0, 0.0);
    }
  }
  workgroupBarrier();
  if (row == 0u) {
    let poolBase = D_POOL + group.x * 24u;
    if (lane < 4u) {
      for (var r = 0u; r < 6u; r++) {
        let c = r * 16u + lane * 4u;
        D[poolBase + r * 4u + lane] = vec4f(partial[c].x, partial[c + 1u].x, partial[c + 2u].x, partial[c + 3u].x);
      }
    }
  }

  // 5. direction = tanh(W_d2 silu(W_d0 hn + b_d0) + b_d2)
  for (var block = 0u; block < 3u; block++) {
    let p = projectPair(row, lane, W_D0W, W_D0B, block);
    let x0 = vec4<f32>(p[0]); let x1 = vec4<f32>(p[1]);
    h[block * 2u] = vec4<NetFloat>(x0 / (1.0 + exp(-clamp(x0, vec4<f32>(-80.0), vec4<f32>(80.0)))));
    h[block * 2u + 1u] = vec4<NetFloat>(x1 / (1.0 + exp(-clamp(x1, vec4<f32>(-80.0), vec4<f32>(80.0)))));
  }
  workgroupBarrier();
  for (var r = 0u; r < 6u; r++) { activations[row * 96u + r * 16u + lane] = h[r]; }
  workgroupBarrier();
  if (lane < 3u) {
    var s = vec4<f32>(weight(W_D2B + lane));
    for (var k = 0u; k < 96u; k++) {
      s = fma(vec4<f32>(activations[row * 96u + k]), vec4<f32>(weight(W_D2W + lane * 96u + k)), s);
    }
    let dir = tanh(clamp(vec4<f32>(vec4<NetFloat>(s)), vec4<f32>(-15.0), vec4<f32>(15.0)));
    partial[row * 16u + lane] = dir;
  }
  workgroupBarrier();
  if (lane < 4u && valid[lane]) {
    let dx = partial[row * 16u][lane];
    let dy = partial[row * 16u + 1u][lane];
    let dz = partial[row * 16u + 2u][lane];
    D[D_DIR + vertex + lane] = vec4f(dx, dy, dz, 0.0);
  }
}

var<workgroup> shPool: array<f32, 96>;
var<workgroup> shH1: array<f32, 96>;

// 1-workgroup global scale controller (eliminates 69x redundant evaluation!)
@compute @workgroup_size(96)
fn nn_scale_head(@builtin(local_invocation_index) c: u32) {
  var sum = 0.0;
  let q = c / 4u; let r = c % 4u;
  for (var g = 0u; g < NTILES; g++) { sum += D[D_POOL + g * 24u + q][r]; }
  shPool[c] = f32(NetFloat(sum / f32(NV)));
  workgroupBarrier();

  var h = weight(W_S0B + c);
  let wBase = W_S0W + c * 96u;
  for (var k = 0u; k < 96u; k++) { h = fma(shPool[k], weight(wBase + k), h); }
  shH1[c] = f32(NetFloat(silu(f32(NetFloat(h)))));
  workgroupBarrier();

  if (c < 3u) {
    var raw = weight(W_S2B + c);
    let w2 = W_S2W + c * 96u;
    for (var k = 0u; k < 96u; k++) { raw = fma(shH1[k], weight(w2 + k), raw); }
    let ctrl = 2.0 * safe_tanh(raw * 0.5) - 1.0;
    shPool[c] = max(D[D_SCAL + 1u][c] + ctrl, MIN_LOG_SCALE);
  }
  workgroupBarrier();
  if (c == 0u) {
    let next = vec3f(shPool[0], shPool[1], shPool[2]);
    D[D_SCAL + 2u] = vec4f(exp(next), 0.0);
    D[D_SCAL + 3u] = vec4f(min(next, vec3f(MAX_LOG_SCALE)), 0.0);
  }
}

@compute @workgroup_size(${WG})
fn propose(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i == 0u) { atomicStore(&AT[A_REFRESH], 0u); }
  if (i >= NV) { return; }
  let scale = D[D_SCAL + 2u].xyz;
  var disp = scale * D[D_DIR + i].xyz;
  if (pinned(i)) { disp = xpos(i) - cand(i); }
  D[D_DISP + i] = vec4f(disp, 0.0);
  atomicStore(&AT[A_FRAC + i], bitcast<u32>(1.0));
}

// ------------------------------------------------------------------------------ DAT
struct Sep { valid: bool, n: vec3f, support: vec3f, gap: f32 };

fn certify(raw_n: vec3f, pos_in: array<vec3f, 3>, pos_n: u32, neg_in: array<vec3f, 3>, neg_n: u32) -> Sep {
  var pos = pos_in; var neg = neg_in;
  let len = length(raw_n);
  if (len <= 1.0e-9) { return Sep(false, vec3f(0.0), neg[0], 0.0); }
  let n = raw_n / len;
  let origin = neg[0];
  var pos_min = dot(n, pos[0] - origin);
  for (var i = 1u; i < pos_n; i++) { pos_min = min(pos_min, dot(n, pos[i] - origin)); }
  var support = neg[0]; var neg_max = 0.0;
  for (var i = 1u; i < neg_n; i++) {
    let pr = dot(n, neg[i] - origin);
    if (pr > neg_max) { neg_max = pr; support = neg[i]; }
  }
  let gap = pos_min - neg_max;
  return Sep(gap > 0.0, n, support, gap);
}

fn certify_unoriented(axis: vec3f, pos: array<vec3f, 3>, pos_n: u32, neg: array<vec3f, 3>, neg_n: u32) -> Sep {
  let r = certify(axis, pos, pos_n, neg, neg_n);
  if (r.valid) { return r; }
  return certify(-axis, pos, pos_n, neg, neg_n);
}

fn feature_cross(u: vec3f, v: vec3f) -> vec3f {
  let u2 = lensq(u); let v2 = lensq(v);
  if (u2 <= 1e-18 || v2 <= 1e-18) { return vec3f(0.0); }
  let c = cross(u, v);
  let c2 = lensq(c);
  if (c2 <= 1.0e-8 * u2 * v2) { return vec3f(0.0); }
  return c / sqrt(c2);
}

fn closest_on_segment(p: vec3f, a: vec3f, b: vec3f) -> vec3f {
  let d = b - a;
  let d2 = lensq(d);
  if (d2 <= 1e-18) { return a; }
  if (lensq(p - a) <= lensq(p - b)) { return a + clamp(dot(p - a, d) / d2, 0.0, 1.0) * d; }
  return b - clamp(dot(p - b, -d) / d2, 0.0, 1.0) * d;
}

fn vt_separator(v: vec3f, a: vec3f, b: vec3f, c: vec3f, eps: f32) -> Sep {
  let pv = array<vec3f, 3>(v, v, v);
  let tri = array<vec3f, 3>(a, b, c);
  let cl = triangle_closest_point(a, b, c, v);
  var best = certify_unoriented(v - cl.p, pv, 1u, tri, 3u);
  if (best.valid && best.gap >= 2.0 * eps) { return best; }
  if (!best.valid) { best = Sep(false, vec3f(0.0), a, 0.0); }
  let fn_ = feature_cross(b - a, c - a);
  for (var i = 0u; i < 4u; i++) {
    var axis = fn_;
    if (i == 1u) { axis = cross(fn_, b - a); }
    else if (i == 2u) { axis = cross(fn_, c - a); }
    else if (i == 3u) { axis = cross(fn_, c - b); }
    let r = certify_unoriented(axis, pv, 1u, tri, 3u);
    if (r.valid && r.gap > best.gap) { best = Sep(true, r.n, r.support, r.gap); }
  }
  return best;
}

fn ee_separator(a0: vec3f, a1: vec3f, b0: vec3f, b1: vec3f, eps: f32) -> Sep {
  let ea = array<vec3f, 3>(a0, a1, a1);
  let eb = array<vec3f, 3>(b0, b1, b1);
  let da = a1 - a0; let db = b1 - b0;
  let st = closest_point_edge_edge(a0, a1, b0, b1, 1e-18);
  let axis0 = a0 + st.x * da - b0 - st.y * db;
  var best = certify_unoriented(axis0, ea, 2u, eb, 2u);
  if (best.valid && best.gap >= 2.0 * eps) { return best; }
  if (!best.valid) { best.gap = 0.0; }
  let da2 = lensq(da); let db2 = lensq(db);
  let cross_axis = feature_cross(db, da);
  for (var i = 1u; i < 8u; i++) {
    var axis = cross_axis;
    if (i == 2u) { axis = a0 - closest_on_segment(a0, b0, b1); }
    else if (i == 3u) { axis = a1 - closest_on_segment(a1, b0, b1); }
    else if (i == 4u) { axis = closest_on_segment(b0, a0, a1) - b0; }
    else if (i == 5u) { axis = closest_on_segment(b1, a0, a1) - b1; }
    else if (i == 6u) { axis = vec3f(0.0); if (da2 > 1e-18) { axis = axis0 - dot(axis0, da) / da2 * da; } }
    else if (i == 7u) { axis = vec3f(0.0); if (db2 > 1e-18) { axis = axis0 - dot(axis0, db) / db2 * db; } }
    let r = certify_unoriented(axis, ea, 2u, eb, 2u);
    if (r.valid && r.gap > best.gap) { best = Sep(true, r.n, r.support, r.gap); }
  }
  return best;
}

fn division_plane(n: vec3f, support: vec3f, gap: f32, pos_approach: f32, neg_approach: f32, eps: f32) -> vec3f {
  var ratio = 0.5;
  if (gap >= 2.0 * eps) {
    let total = pos_approach + neg_approach;
    if (total > 0.0) { ratio = neg_approach / total; }
    let lo = max(0.05, eps / gap);
    ratio = clamp(ratio, lo, 1.0 - lo);
  }
  return support + (ratio * gap) * n;
}

fn plane_truncation_t(v: vec3f, dv: vec3f, n: vec3f, d: vec3f, min_dist: f32) -> f32 {
  let s0 = dot(n, v - d) - min_dist;
  let s1 = s0 + dot(n, dv);
  if (s0 < 0.0) {
    if (s1 >= s0) { return 1.0; }
    return 0.0;
  }
  if (s1 >= 0.0) { return 1.0; }
  return clamp(s0 / (s0 - s1) * GAMMA, 0.0, 1.0);
}

fn pair_eps(a: vec3f, b: vec3f, c: vec3f, d: vec3f) -> f32 {
  let first = max(maxc(abs(a)), maxc(abs(b)));
  let second = max(maxc(abs(c)), maxc(abs(d)));
  return separation_eps(max(1.0, max(first, second)));
}

fn clip_vertex(i: u32, pos: vec3f, delta: vec3f, n: vec3f, plane: vec3f, eps: f32) {
  let t = plane_truncation_t(pos, delta, n, plane, eps);
  if (t < 1.0) { atomicMin(&AT[A_FRAC + i], bitcast<u32>(max(t, 0.0))); }
}

@compute @workgroup_size(${DAT_WG})
fn dat_vt(@builtin(global_invocation_id) gid: vec3u) {
  let nvt = min(atomicLoad(&AT[A_VTCOUNT]), CAP_VT);
  let k = gid.x;
  if (k >= nvt) { return; }
  let v = PL[P_VT + 2u * k]; let f = PL[P_VT + 2u * k + 1u];
  let t0 = ST[S_FACES + 3u * f]; let t1 = ST[S_FACES + 3u * f + 1u]; let t2 = ST[S_FACES + 3u * f + 2u];
  let pv = cand(v); let p0 = cand(t0); let p1 = cand(t1); let p2 = cand(t2);
  let dv = D[D_DISP + v].xyz; let d0 = D[D_DISP + t0].xyz; let d1 = D[D_DISP + t1].xyz; let d2 = D[D_DISP + t2].xyz;
  let eps = pair_eps(pv, p0, p1, p2);
  // Conservative swept-AABB early-out
  let pv1 = pv + dv; let p01 = p0 + d0; let p11 = p1 + d1; let p21 = p2 + d2;
  let vLo = min(pv, pv1); let vHi = max(pv, pv1);
  let tLo = min(min(min(p0, p01), min(p1, p11)), min(p2, p21));
  let tHi = max(max(max(p0, p01), max(p1, p11)), max(p2, p21));
  let pad = vec3f(2.0 * eps);
  if (any(vHi + pad < tLo) || any(tHi + pad < vLo)) { return; }
  let sep = vt_separator(pv, p0, p1, p2, eps);
  if (!sep.valid) { return; }
  let v_app = max(-dot(sep.n, dv), 0.0);
  let t_app = max(max(dot(sep.n, d0), dot(sep.n, d1)), max(dot(sep.n, d2), 0.0));
  let plane = division_plane(sep.n, sep.support, sep.gap, v_app, t_app, eps);
  clip_vertex(v, pv, dv, sep.n, plane, eps);
  clip_vertex(t0, p0, d0, -sep.n, plane, eps);
  clip_vertex(t1, p1, d1, -sep.n, plane, eps);
  clip_vertex(t2, p2, d2, -sep.n, plane, eps);
}

@compute @workgroup_size(${DAT_WG})
fn dat_ee(@builtin(global_invocation_id) gid: vec3u) {
  let nee = min(atomicLoad(&AT[A_EECOUNT]), CAP_EE);
  let k = gid.x;
  if (k >= nee) { return; }
  let ea = PL[P_EE + 2u * k]; let eb = PL[P_EE + 2u * k + 1u];
  let a0 = ST[S_EDGES + 2u * ea]; let a1 = ST[S_EDGES + 2u * ea + 1u];
  let b0 = ST[S_EDGES + 2u * eb]; let b1 = ST[S_EDGES + 2u * eb + 1u];
  let pa0 = cand(a0); let pa1 = cand(a1); let pb0 = cand(b0); let pb1 = cand(b1);
  let da0 = D[D_DISP + a0].xyz; let da1 = D[D_DISP + a1].xyz; let db0 = D[D_DISP + b0].xyz; let db1 = D[D_DISP + b1].xyz;
  let eps = pair_eps(pa0, pa1, pb0, pb1);
  // Conservative swept-AABB early-out
  let pa01 = pa0 + da0; let pa11 = pa1 + da1; let pb01 = pb0 + db0; let pb11 = pb1 + db1;
  let e0Lo = min(min(pa0, pa01), min(pa1, pa11));
  let e0Hi = max(max(pa0, pa01), max(pa1, pa11));
  let e1Lo = min(min(pb0, pb01), min(pb1, pb11));
  let e1Hi = max(max(pb0, pb01), max(pb1, pb11));
  let pad = vec3f(2.0 * eps);
  if (any(e0Hi + pad < e1Lo) || any(e1Hi + pad < e0Lo)) { return; }
  let sep = ee_separator(pa0, pa1, pb0, pb1, eps);
  if (!sep.valid) { return; }
  let a_app = max(max(-dot(sep.n, da0), -dot(sep.n, da1)), 0.0);
  let b_app = max(max(dot(sep.n, db0), dot(sep.n, db1)), 0.0);
  let plane = division_plane(sep.n, sep.support, sep.gap, a_app, b_app, eps);
  clip_vertex(a0, pa0, da0, sep.n, plane, eps);
  clip_vertex(a1, pa1, da1, sep.n, plane, eps);
  clip_vertex(b0, pb0, db0, -sep.n, plane, eps);
  clip_vertex(b1, pb1, db1, -sep.n, plane, eps);
}

fn project_vertex(i: u32) -> vec3f {
  let point = cand(i);
  let frac = bitcast<f32>(atomicLoad(&AT[A_FRAC + i]));
  let direction = D[D_DISP + i].xyz * frac;
  let reference = D[D_REF + i].xyz;
  let offset = point - reference;
  let a = dot(direction, direction);
  let b = 2.0 * dot(offset, direction);
  let c = dot(offset, offset) - DAT_RADIUS * DAT_RADIUS;
  var budget = 1.0;
  if (length(offset + direction) > DAT_RADIUS && a > 0.0) {
    let disc = sqrt(max(b * b - 4.0 * a * c, 0.0));
    var root = 0.0;
    if (b >= 0.0) { root = -2.0 * c / max(b + disc, 1.0e-30); }
    else { root = (-b + disc) / max(2.0 * a, 1.0e-30); }
    budget = clamp(root, 0.0, 1.0);
  }
  let step = direction * budget;
  let pos = point + step;
  if (budget < 1.0 || length(pos - reference) >= DAT_RADIUS * (1.0 - 1e-6)) { atomicMax(&AT[A_REFRESH], 1u); }
  D[D_CAND + i] = vec4f(pos, 0.0);
  return step;
}

@compute @workgroup_size(${WG})
fn dat_apply(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i == 0u) { D[D_SCAL + 1u] = D[D_SCAL + 3u]; }
  if (i >= NV) { return; }
  let step = project_vertex(i);
  D[D_LG + i] = D[D_GRAD + i];
  D[D_LU + i] = vec4f(step, 0.0);
}

@compute @workgroup_size(${WG})
fn dat_apply_predictor(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= NV) { return; }
  _ = project_vertex(i);
}

@compute @workgroup_size(${WG})
fn finish(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= NV) { return; }
  let x = cand(i);
  let prevV = D[D_V + i].xyz;
  var newV = (x - xpos(i)) / DT;
  // Mild high-frequency reversal damping (> 90 deg velocity flip in a single 3.3 ms step)
  let relDamp = P.damp_params.x;
  if (relDamp > 0.0) {
    let newSq = dot(newV, newV);
    let prevSq = dot(prevV, prevV);
    if (newSq > 1.0e-12 && prevSq > 1.0e-12) {
      let cosAngle = dot(newV, prevV) * inverseSqrt(newSq * prevSq);
      let rev = max(0.0, -cosAngle);
      newV *= 1.0 - min(0.45, relDamp * 2.5) * rev;
    }
  }
  D[D_VP + i] = vec4f(prevV, 0.0);
  D[D_V + i] = vec4f(newV, 0.0);
  D[D_RAWV + i] = vec4f(newV, 0.0);
  D[D_X + i] = vec4f(x, 0.0);
}

// 1-ring relative velocity damping + quadratic micro-settling (matches official NeDO WebGPU solver)
@compute @workgroup_size(${WG})
fn damp_velocity(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= NV) { return; }
  let relDamp = P.damp_params.x;
  let sleepSpeed = P.damp_params.y;
  let sleepFactor = P.damp_params.z;
  if (relDamp <= 0.0 && sleepSpeed <= 0.0) { return; }
  var v = D[D_RAWV + i].xyz;
  if (relDamp > 0.0) {
    let begin = ST[S_GRAPHPTR + i];
    let end = ST[S_GRAPHPTR + i + 1u];
    var avg = vec3f(0.0);
    for (var e = begin; e < end; e++) {
      avg += D[D_RAWV + ST[S_GRAPH + e]].xyz;
    }
    avg /= f32(max(end - begin, 1u));
    v = mix(v, avg, relDamp);
  }
  if (sleepSpeed > 0.0) {
    let speed = length(v);
    let remain = 1.0 - smoothstep(0.0, sleepSpeed, speed);
    let w = remain * remain;
    v *= mix(1.0, sleepFactor, w);
  }
  if (pinned(i)) { v = vec3f(0.0); }
  D[D_V + i] = vec4f(v, 0.0);
}

// ------------------------------------------------------------------------------ 3-level Clustered AABB BVH
fn leafBase(group: u32) -> u32 { return TOTAL_CLUSTERS + group * 8u; }
fn primBase(group: u32) -> u32 { return TOTAL_CLUSTERS * 9u + group * 64u; }

fn boxDistanceSq(lo: vec3f, hi: vec3f, box: Bounds) -> f32 {
  let gap = max(max(lo - box.hi, box.lo - hi), vec3f(0.0));
  return dot(gap, gap);
}

fn near_contains(a: u32, b: u32) -> bool {
  var lo = ST[S_NEARPTR + a]; var hi = ST[S_NEARPTR + a + 1u];
  if (lo >= hi) { return false; }
  if (b < ST[S_NEAR + lo] || b > ST[S_NEAR + hi - 1u]) { return false; }
  while (lo < hi) {
    let mid = (lo + hi) / 2u;
    let x = ST[S_NEAR + mid];
    if (x == b) { return true; }
    if (x < b) { lo = mid + 1u; } else { hi = mid; }
  }
  return false;
}

var<workgroup> wgRefresh: u32;
var<workgroup> bvhLows: array<vec3f, 64>;
var<workgroup> bvhHighs: array<vec3f, 64>;

// Single dispatch: early-outs when cached; otherwise snapshots D_REF and builds 3-level AABB hierarchy
@compute @workgroup_size(64)
fn refit_snapshot(@builtin(workgroup_id) gid: vec3u, @builtin(local_invocation_index) lane: u32) {
  if (lane == 0u) {
    wgRefresh = atomicLoad(&AT[A_REFRESH]);
    if (gid.x == 0u) {
      let vtWgs = (NS * QUERY_LANES + 63u) / 64u;
      let eeWgs = (NE * QUERY_LANES + 63u) / 64u;
      IND[0u] = select(0u, vtWgs, wgRefresh != 0u); IND[1u] = 1u; IND[2u] = 1u;
      IND[3u] = select(0u, eeWgs, wgRefresh != 0u); IND[4u] = 1u; IND[5u] = 1u;
    }
  }
  if (workgroupUniformLoad(&wgRefresh) == 0u) { return; }

  let vertex = gid.x * 64u + lane;
  if (vertex == 0u) {
    atomicAdd(&AT[A_DETECTS], 1u);
    atomicStore(&AT[A_VTCOUNT], 0u);
    atomicStore(&AT[A_EECOUNT], 0u);
  }
  if (vertex < NV) { D[D_REF + vertex] = D[D_CAND + vertex]; }
  if (gid.x >= TOTAL_CLUSTERS) { return; }

  var lo = vec3f(3.402823e38);
  var hi = -lo;
  if (gid.x < FACE_GROUPS) {
    let slot = gid.x * 64u + lane;
    if (slot < NF) {
      let f = ST[S_ORDER + slot];
      let a = cand(ST[S_FACES + 3u * f]);
      let b = cand(ST[S_FACES + 3u * f + 1u]);
      let c = cand(ST[S_FACES + 3u * f + 2u]);
      lo = min(a, min(b, c));
      hi = max(a, max(b, c));
    }
  } else {
    let slot = (gid.x - FACE_GROUPS) * 64u + lane;
    if (slot < NE) {
      let e = ST[S_ORDER + NF + slot];
      let a = cand(ST[S_EDGES + 2u * e]);
      let b = cand(ST[S_EDGES + 2u * e + 1u]);
      lo = min(a, b);
      hi = max(a, b);
    }
  }
  BVH[primBase(gid.x) + lane] = Bounds(lo, 0.0, hi, 0.0);
  bvhLows[lane] = lo;
  bvhHighs[lane] = hi;
  workgroupBarrier();
  for (var stride = 1u; stride < 64u; stride *= 2u) {
    if ((lane % (stride * 2u)) == 0u) {
      bvhLows[lane] = min(bvhLows[lane], bvhLows[lane + stride]);
      bvhHighs[lane] = max(bvhHighs[lane], bvhHighs[lane + stride]);
      if (stride == 4u) {
        BVH[leafBase(gid.x) + lane / 8u] = Bounds(bvhLows[lane], 0.0, bvhHighs[lane], 0.0);
      }
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    BVH[gid.x] = Bounds(bvhLows[0], 0.0, bvhHighs[0], 0.0);
  }
}

fn point_tri_dist2(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> f32 { return lensq(p - triangle_closest_point(a, b, c, p).p); }
fn edge_edge_dist2(a: vec3f, b: vec3f, c: vec3f, d: vec3f) -> f32 {
  let st = closest_point_edge_edge(a, b, c, d, EDGE_EPS);
  return lensq((a + st.x * (b - a)) - (c + st.y * (d - c)));
}

@compute @workgroup_size(64)
fn query_vt(@builtin(global_invocation_id) gid: vec3u) {
  let qid = gid.x / QUERY_LANES;
  if (qid >= NS) { return; }
  let v = ST[S_ORDER + NF + NE + qid];
  let p = cand(v);
  if (!(abs(p.x) < 1.0e4 && abs(p.y) < 1.0e4 && abs(p.z) < 1.0e4)) { return; }
  let r2 = QUERY_RADIUS * QUERY_RADIUS;
  let cut2 = (QUERY_RADIUS + 1.0e-6) * (QUERY_RADIUS + 1.0e-6);
  let restExcl2 = REST_EXCLUSION * REST_EXCLUSION;

  for (var group = gid.x % QUERY_LANES; group < FACE_GROUPS; group += QUERY_LANES) {
    if (boxDistanceSq(p, p, BVH[group]) > cut2) { continue; }
    for (var leaf = 0u; leaf < 8u; leaf++) {
      if (boxDistanceSq(p, p, BVH[leafBase(group) + leaf]) > cut2) { continue; }
      let begin = group * 64u + leaf * 8u;
      let end = min(begin + 8u, NF);
      var hits = 0u;
      for (var slot = begin; slot < end; slot++) {
        if (boxDistanceSq(p, p, BVH[primBase(group) + (slot % 64u)]) > cut2) { continue; }
        let f = ST[S_ORDER + slot];
        let i0 = ST[S_FACES + 3u * f]; let i1 = ST[S_FACES + 3u * f + 1u]; let i2 = ST[S_FACES + 3u * f + 2u];
        if (near_contains(i0, v) || near_contains(i1, v) || near_contains(i2, v)) { continue; }
        if (point_tri_dist2(p, cand(i0), cand(i1), cand(i2)) >= r2) { continue; }
        let sameComp = ST[S_COMP + v] == ST[S_COMP + i0];
        let excl = select(REST_EXCLUSION, SELF_REST_EXCL, IS_TET && sameComp);
        if (excl > 0.0 && point_tri_dist2(rest(v), rest(i0), rest(i1), rest(i2)) < excl * excl) { continue; }
        hits |= 1u << (slot - begin);
      }
      if (hits == 0u) { continue; }
      let count = countOneBits(hits);
      var dst = atomicAdd(&AT[A_VTCOUNT], count);
      while (hits != 0u && dst < CAP_VT) {
        let bit = firstTrailingBit(hits);
        PL[P_VT + 2u * dst] = v;
        PL[P_VT + 2u * dst + 1u] = ST[S_ORDER + begin + bit];
        hits &= hits - 1u;
        dst++;
      }
    }
  }
}

@compute @workgroup_size(64)
fn query_ee(@builtin(global_invocation_id) gid: vec3u) {
  let qid = gid.x / QUERY_LANES;
  if (qid >= NE) { return; }
  let e = ST[S_ORDER + NF + qid];
  let a0 = ST[S_EDGES + 2u * e]; let a1 = ST[S_EDGES + 2u * e + 1u];
  let pa0 = cand(a0); let pa1 = cand(a1);
  let eLo = min(pa0, pa1); let eHi = max(pa0, pa1);
  if (!(maxc(abs(eLo)) < 1.0e4 && maxc(abs(eHi)) < 1.0e4)) { return; }
  let r2 = QUERY_RADIUS * QUERY_RADIUS;
  let cut2 = (QUERY_RADIUS + 1.0e-6) * (QUERY_RADIUS + 1.0e-6);
  let restExcl2 = REST_EXCLUSION * REST_EXCLUSION;

  for (var g = gid.x % QUERY_LANES; g < EDGE_GROUPS; g += QUERY_LANES) {
    let group = FACE_GROUPS + g;
    if (boxDistanceSq(eLo, eHi, BVH[group]) > cut2) { continue; }
    for (var leaf = 0u; leaf < 8u; leaf++) {
      if (boxDistanceSq(eLo, eHi, BVH[leafBase(group) + leaf]) > cut2) { continue; }
      let begin = g * 64u + leaf * 8u;
      let end = min(begin + 8u, NE);
      var hits = 0u;
      for (var slot = begin; slot < end; slot++) {
        if (boxDistanceSq(eLo, eHi, BVH[primBase(group) + (slot % 64u)]) > cut2) { continue; }
        let o = ST[S_ORDER + NF + slot];
        if (o <= e) { continue; }
        let b0 = ST[S_EDGES + 2u * o]; let b1 = ST[S_EDGES + 2u * o + 1u];
        if (near_contains(a0, b0) || near_contains(a0, b1) || near_contains(a1, b0) || near_contains(a1, b1)) { continue; }
        if (edge_edge_dist2(pa0, pa1, cand(b0), cand(b1)) >= r2) { continue; }
        let sameComp = ST[S_COMP + a0] == ST[S_COMP + b0];
        let excl = select(REST_EXCLUSION, SELF_REST_EXCL, IS_TET && sameComp);
        if (excl > 0.0 && edge_edge_dist2(rest(a0), rest(a1), rest(b0), rest(b1)) < excl * excl) { continue; }
        hits |= 1u << (slot - begin);
      }
      if (hits == 0u) { continue; }
      let count = countOneBits(hits);
      var dst = atomicAdd(&AT[A_EECOUNT], count);
      while (hits != 0u && dst < CAP_EE) {
        let bit = firstTrailingBit(hits);
        PL[P_EE + 2u * dst] = e;
        PL[P_EE + 2u * dst + 1u] = ST[S_ORDER + NF + begin + bit];
        hits &= hits - 1u;
        dst++;
      }
    }
  }
}

fn write_pair_dispatch() {
  let nvt = min(atomicLoad(&AT[A_VTCOUNT]), CAP_VT);
  let nee = min(atomicLoad(&AT[A_EECOUNT]), CAP_EE);
  let vtWgs = (nvt + ${DAT_WG - 1}u) / ${DAT_WG}u;
  let eeWgs = (nee + ${DAT_WG - 1}u) / ${DAT_WG}u;
  let predOn = atomicLoad(&AT[A_ROUND]) != 0u;
  IND[6u] = vtWgs; IND[7u] = 1u; IND[8u] = 1u;
  IND[9u] = eeWgs; IND[10u] = 1u; IND[11u] = 1u;
  IND[12u] = select(0u, (NV + ${WG - 1}u) / ${WG}u, predOn); IND[13u] = 1u; IND[14u] = 1u;
  IND[15u] = select(0u, vtWgs, predOn); IND[16u] = 1u; IND[17u] = 1u;
  IND[18u] = select(0u, eeWgs, predOn); IND[19u] = 1u; IND[20u] = 1u;
}

@compute @workgroup_size(1)
fn update_pair_dispatch() {
  atomicStore(&AT[A_REFRESH], 0u);
  write_pair_dispatch();
}

@compute @workgroup_size(1)
fn end_predictor_cycle() {
  if (atomicLoad(&AT[A_REFRESH]) == 0u) { atomicStore(&AT[A_ROUND], 0u); }
  atomicStore(&AT[A_REFRESH], 0u);
  write_pair_dispatch();
}
`;
}

// indirect argument slots (in u32 words)
const IND_QVT = 0;
const IND_QEE = 3;
const IND_VT = 6;
const IND_EE = 9;
const IND_PRED_V = 12;
const IND_PRED_VT = 15;
const IND_PRED_EE = 18;

export class NedoGPU {
  static async create(device, pack, weights, options = {}) {
    const sim = new NedoGPU(device, pack, weights, options);
    await sim.#makePipelines();
    return sim;
  }

  constructor(device, pack, weights, options) {
    const { meta, arrays } = pack;
    this.device = device;
    this.meta = meta;
    this.arrays = arrays;
    this.useF16 = device.features?.has("shader-f16") ?? false;
    const N = meta.numVerts;
    this.N = N;
    this.numSurface = meta.numSurface;
    this.isTet = meta.kind === "tet";
    this.iterations = options.iterations ?? meta.live.iterations ?? 5;
    this.dt = meta.physics.dt;
    this.damping = options.damping ?? 0;
    this.pullStiffness = options.pullStiffness ?? (this.isTet ? 65.0 : Math.max(16.0, 59400 / N));
    this.time = 0;
    this.steps = 0;
    this.iterDone = 0; // mid-step progress: 0 .. iterations
    this.positionVersion = 0;
    const capVT = Math.max(8192, (options.vtPerVertex ?? 40) * meta.numSurface);
    const capEE = Math.max(8192, (options.eePerEdge ?? 32) * meta.numEdges);

    // ---- Morton-sorted spatial order for BVH leaves & queries
    const rest = arrays.rest;
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < N; i++) {
      for (let a = 0; a < 3; a++) {
        const v = rest[3 * i + a];
        if (v < lo[a]) lo[a] = v;
        if (v > hi[a]) hi[a] = v;
      }
    }
    const invSpan = [0, 1, 2].map((a) => 1 / Math.max(hi[a] - lo[a], 1e-6));
    const faces = arrays.faces;
    const edges = arrays.edges;
    const fOrder = mortonOrder(meta.numFaces, (f) => {
      const a = faces[3 * f], b = faces[3 * f + 1], c = faces[3 * f + 2];
      return [(rest[3 * a] + rest[3 * b] + rest[3 * c]) / 3, (rest[3 * a + 1] + rest[3 * b + 1] + rest[3 * c + 1]) / 3, (rest[3 * a + 2] + rest[3 * b + 2] + rest[3 * c + 2]) / 3];
    }, lo, invSpan);
    const eOrder = mortonOrder(meta.numEdges, (e) => {
      const a = edges[2 * e], b = edges[2 * e + 1];
      return [0.5 * (rest[3 * a] + rest[3 * b]), 0.5 * (rest[3 * a + 1] + rest[3 * b + 1]), 0.5 * (rest[3 * a + 2] + rest[3 * b + 2])];
    }, lo, invSpan);
    const vOrder = mortonOrder(meta.numSurface, (v) => [rest[3 * v], rest[3 * v + 1], rest[3 * v + 2]], lo, invSpan);
    const bvhOrder = new Uint32Array(meta.numFaces + meta.numEdges + meta.numSurface);
    bvhOrder.set(fOrder, 0);
    bvhOrder.set(eOrder, meta.numFaces);
    bvhOrder.set(vOrder, meta.numFaces + meta.numEdges);

    // ---- connected component IDs per vertex (for inter-body vs same-solid self-contact filtering)
    const parent = Int32Array.from({ length: N }, (_, i) => i);
    const find = (a) => { while (parent[a] !== a) a = parent[a] = parent[parent[a]]; return a; };
    const union = (a, b) => { const ra = find(a), rb = find(b); if (ra !== rb) parent[rb] = ra; };
    if (this.isTet && arrays.tets) {
      for (let t = 0; t < arrays.tets.length; t += 4) {
        const a = arrays.tets[t];
        union(a, arrays.tets[t + 1]); union(a, arrays.tets[t + 2]); union(a, arrays.tets[t + 3]);
      }
    } else if (arrays.faces) {
      for (let f = 0; f < arrays.faces.length; f += 3) {
        const a = arrays.faces[f];
        union(a, arrays.faces[f + 1]); union(a, arrays.faces[f + 2]);
      }
    }
    const compMap = new Map();
    const compArr = new Uint32Array(N);
    for (let i = 0; i < N; i++) {
      const r = find(i);
      if (!compMap.has(r)) compMap.set(r, compMap.size);
      compArr[i] = compMap.get(r);
    }

    // ---- static buffer
    const staticArrays = { ...arrays, order: bvhOrder, comp: compArr };
    const orderKeys = ["rest", "mass", "pinned", "faces", "edges", "hinges", "bendW", "dm", "area", "tets", "tetDm", "tetVol",
      "incEPtr", "incE", "incHPtr", "incH", "graphPtr", "graph", "nearPtr", "near", "order", "comp"];
    const S = {};
    let words = 0;
    for (const k of orderKeys) { S[k] = words; words += staticArrays[k] ? staticArrays[k].length : 0; }
    const st = new Uint32Array(Math.max(words, 4));
    for (const k of orderKeys) {
      if (staticArrays[k]) st.set(new Uint32Array(staticArrays[k].buffer, staticArrays[k].byteOffset, staticArrays[k].length), S[k]);
    }

    // ---- packed weights (block-32 vec2 layout for dense tiled matmuls, even-padded for array<vec2<NetFloat>>)
    const denseSet = new Set([
      "input_encoder.0.weight", "input_encoder.2.weight",
      "blocks.0.projection.weight", "blocks.0.mlp.0.weight", "blocks.0.mlp.2.weight",
      "direction_head.0.weight",
    ]);
    const W = {};
    const weightChunks = [];
    let wElems = 0;
    for (const k of Object.keys(weights.meta.arrays)) {
      const a = weights.arrays[k];
      let packed;
      if (denseSet.has(k)) {
        const [rows, cols] = weights.meta.shapes[k];
        packed = packDensePairs(a, rows, cols);
      } else {
        packed = a;
      }
      W[k] = wElems;
      const paddedLen = (packed.length + 1) & ~1; // even element count for vec2 alignment
      weightChunks.push([wElems, packed]);
      wElems += paddedLen;
    }
    const wtF32 = new Float32Array(Math.max(wElems, 4));
    for (const [off, chunk] of weightChunks) wtF32.set(chunk, off);
    let wtUpload;
    if (this.useF16) {
      const wt16 = new Uint16Array(wtF32.length);
      for (let i = 0; i < wtF32.length; i++) wt16[i] = f32ToF16(wtF32[i]);
      wtUpload = wt16;
    } else {
      wtUpload = wtF32;
    }
    const w = (k) => {
      if (!(k in W)) throw new Error(`missing weight ${k}`);
      return W[k];
    };

    // ---- dynamic regions (vec4f each)
    const NC = meta.colliders.length;
    const nwgV = Math.ceil(N / WG);
    const ntiles = Math.ceil(N / 16);
    const cornerSlots = this.isTet ? Math.max(1, meta.numTets * 4) : Math.max(1, (meta.numFaces + meta.numHinges) * 4);
    const Dl = {};
    let dwords = 0;
    for (const [k, size] of [
      ["X", N], ["V", N], ["VP", N], ["RAWV", N], ["INERT", N], ["TARGET", N], ["CAND", N], ["GRAD", N], ["LG", N],
      ["LU", N], ["REF", N], ["DISP", N], ["DIR", N], ["PULL", N], ["BODY", 2 * N * NC],
      ["PART", nwgV], ["POOL", ntiles * 24], ["SCAL", 8], ["CORNER", cornerSlots],
    ]) {
      Dl[k] = dwords; dwords += size;
    }
    this.D = Dl;

    // hidden buffer (NetFloat: f16 or f32)
    const H = { H0: 0, N1: 96 * N, MEAN: 2 * 96 * N };
    const hElems = 3 * 96 * N;
    const hBytes = hElems * (this.useF16 ? 2 : 4);

    // atomics buffer (u32)
    const A = { CG: 0, FRAC: 3 * N, VTCOUNT: 4 * N, EECOUNT: 4 * N + 1, REFRESH: 4 * N + 2, DETECTS: 4 * N + 3, ROUND: 4 * N + 4, LAST_REFRESH: 4 * N + 5 };
    const awords = 4 * N + 16;
    this.A = A;

    // pair list buffer (u32)
    const Pl = { VT: 0, EE: 2 * capVT };
    const pwords = Pl.EE + 2 * capEE;

    // BVH bounds buffer (Bounds = 32 bytes each)
    const faceGroups = Math.ceil(meta.numFaces / 64);
    const edgeGroups = Math.ceil(meta.numEdges / 64);
    const totalClusters = Math.max(1, faceGroups + edgeGroups);
    const bvhCount = totalClusters * 73; // 1 cluster + 8 leaves + 64 primitives per cluster
    this.refitWgs = Math.max(nwgV, totalClusters);

    const el = meta.elastic;
    const ph = meta.physics;
    const so = meta.solver;
    // Match official NeDO solver: 0.005 m for volumetric solids, 0.02 m for cloth
    const queryRadius = options.queryRadius ?? so.queryRadius;
    const gamma = so.gamma;
    this.queryRadius = queryRadius;
    const selfRestExcl = this.isTet ? Math.max(so.restExclusion, 2.0 * (meta.meanEdge ?? 0.024)) : so.restExclusion;

    const layout = {
      useF16: this.useF16,
      u: {
        NV: N, NS: meta.numSurface, NF: meta.numFaces, NE: meta.numEdges, NH: meta.numHinges, NTET: meta.numTets,
        NC, NWG_V: nwgV, NTILES: ntiles,
        FACE_GROUPS: faceGroups, EDGE_GROUPS: edgeGroups, TOTAL_CLUSTERS: totalClusters,
        FREE_COUNT: Math.max(1, 3 * (N - arrays.pinned.reduce((a, b) => a + b, 0))),
        CAP_VT: capVT, CAP_EE: capEE,
        S_REST: S.rest, S_MASS: S.mass, S_PIN: S.pinned, S_FACES: S.faces, S_EDGES: S.edges, S_HINGES: S.hinges,
        S_BENDW: S.bendW, S_DM: S.dm, S_AREA: S.area, S_TETS: S.tets, S_TETDM: S.tetDm, S_TETVOL: S.tetVol,
        S_INCEPTR: S.incEPtr, S_INCE: S.incE, S_INCHPTR: S.incHPtr, S_INCH: S.incH, S_GRAPHPTR: S.graphPtr,
        S_GRAPH: S.graph, S_NEARPTR: S.nearPtr, S_NEAR: S.near, S_ORDER: S.order, S_COMP: S.comp,
        D_X: Dl.X, D_V: Dl.V, D_VP: Dl.VP, D_RAWV: Dl.RAWV, D_INERT: Dl.INERT, D_TARGET: Dl.TARGET, D_CAND: Dl.CAND, D_GRAD: Dl.GRAD,
        D_LG: Dl.LG, D_LU: Dl.LU, D_REF: Dl.REF, D_DISP: Dl.DISP, D_DIR: Dl.DIR, D_PULL: Dl.PULL,
        D_BODY: Dl.BODY, D_PART: Dl.PART, D_POOL: Dl.POOL, D_SCAL: Dl.SCAL, D_CORNER: Dl.CORNER,
        H_H0: H.H0, H_N1: H.N1, H_MEAN: H.MEAN,
        A_CG: A.CG, A_FRAC: A.FRAC, A_VTCOUNT: A.VTCOUNT, A_EECOUNT: A.EECOUNT, A_REFRESH: A.REFRESH,
        A_DETECTS: A.DETECTS, A_ROUND: A.ROUND, A_LAST_REFRESH: A.LAST_REFRESH,
        P_VT: Pl.VT, P_EE: Pl.EE,
        W_ENC0W: w("input_encoder.0.weight"), W_ENC0B: w("input_encoder.0.bias"),
        W_ENC2W: w("input_encoder.2.weight"), W_ENC2B: w("input_encoder.2.bias"),
        W_N1W: w("blocks.0.norm1.weight"), W_N1B: w("blocks.0.norm1.bias"),
        W_PROJW: w("blocks.0.projection.weight"), W_PROJB: w("blocks.0.projection.bias"),
        W_N2W: w("blocks.0.norm2.weight"), W_N2B: w("blocks.0.norm2.bias"),
        W_M0W: w("blocks.0.mlp.0.weight"), W_M0B: w("blocks.0.mlp.0.bias"),
        W_M2W: w("blocks.0.mlp.2.weight"), W_M2B: w("blocks.0.mlp.2.bias"),
        W_ONW: w("output_norm.weight"), W_ONB: w("output_norm.bias"),
        W_D0W: w("direction_head.0.weight"), W_D0B: w("direction_head.0.bias"),
        W_D2W: w("direction_head.2.weight"), W_D2B: w("direction_head.2.bias"),
        W_S0W: w("scale_head.0.weight"), W_S0B: w("scale_head.0.bias"),
        W_S2W: w("scale_head.2.weight"), W_S2B: w("scale_head.2.bias"),
      },
      f: {
        DT: ph.dt, GRAVITY: ph.gravity, BODY_RADIUS: ph.bodyRadius, BODY_K: ph.bodyStiffness,
        CLOTH_RADIUS: ph.clothRadius, CLOTH_K: ph.clothStiffness, FRICTION_EPS: ph.frictionEps,
        BODY_FRICTION: ph.friction, CLOTH_FRICTION: ph.clothFriction,
        MU: el.mu, BULK: el.bulk ?? 0, SLOPE: el.slope ?? 0, LAM: el.lam ?? 1,
        GAMMA: gamma, DAT_RADIUS: 0.5 * gamma * queryRadius, QUERY_RADIUS: queryRadius,
        MAX_LOG_SCALE: Math.log(0.5 * gamma * queryRadius), MIN_LOG_SCALE: -20.0,
        EDGE_EPS: so.edgeEps, REST_EXCLUSION: so.restExclusion, SELF_REST_EXCL: selfRestExcl,
        CG_SCALE: 1048576.0,
      },
      colliders: meta.colliders,
    };
    this.layout = layout;
    this.source = shaderSource(layout) + `\nconst IS_TET = ${this.isTet};\n`;
    if (options.patchSource) this.source = options.patchSource(this.source);

    const mk = (size, usage, label) => device.createBuffer({ size: Math.max(16, Math.ceil(size / 16) * 16), usage, label });
    const S_ = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    this.bST = mk(st.byteLength, S_, "static");
    this.bWT = mk(wtUpload.byteLength, S_, "weights");
    this.bD = mk(dwords * 16, S_, "dynamic");
    this.bHB = mk(hBytes, S_, "hidden");
    this.bAT = mk(awords * 4, S_, "atomics");
    this.bPL = mk(pwords * 4, S_, "pairs");
    this.bBVH = mk(bvhCount * 32, S_, "bvh");
    this.bU = mk(48, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, "params");
    this.bIND = mk(24 * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, "indirect");
    device.queue.writeBuffer(this.bST, 0, st);
    device.queue.writeBuffer(this.bWT, 0, wtUpload);
    this.readBuf = device.createBuffer({ size: N * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.statBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.ring = [0, 1].map(() => ({ buf: device.createBuffer({ size: N * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), busy: false }));
    this.reading = false;
    this.statReading = false;
    this.capVT = capVT;
    this.capEE = capEE;
    this.pull = null;
    this.grabVertex = 0xffffffff;
  }

  get isMidStep() { return this.iterDone > 0; }
  get remainingIterations() { return this.iterations - this.iterDone; }

  async #makePipelines() {
    const device = this.device;
    const module = device.createShaderModule({ code: this.source, label: "nedo" });
    const info = await module.getCompilationInfo?.();
    if (info) {
      const errors = info.messages.filter((m) => m.type === "error");
      if (errors.length) {
        const lines = this.source.split("\n");
        throw new Error(errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}\n  ${lines[m.lineNum - 1]}`).join("\n"));
      }
    }
    const storage = (ro) => ({ visibility: GPUShaderStage.COMPUTE, buffer: { type: ro ? "read-only-storage" : "storage" } });
    const bgl0 = device.createBindGroupLayout({
      entries: [
        { binding: 0, ...storage(true) },
        { binding: 1, ...storage(true) },
        { binding: 2, ...storage(false) },
        { binding: 3, ...storage(false) },
        { binding: 4, ...storage(false) },
        { binding: 5, ...storage(false) },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        { binding: 7, ...storage(false) },
      ],
    });
    const bgl1 = device.createBindGroupLayout({ entries: [{ binding: 0, ...storage(false) }] });
    const layoutA = device.createPipelineLayout({ bindGroupLayouts: [bgl0] });
    const layoutB = device.createPipelineLayout({ bindGroupLayouts: [bgl0, bgl1] });
    this.bg0 = device.createBindGroup({
      layout: bgl0,
      entries: [this.bST, this.bWT, this.bD, this.bHB, this.bAT, this.bPL, this.bU, this.bBVH].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    this.bg1 = device.createBindGroup({ layout: bgl1, entries: [{ binding: 0, resource: { buffer: this.bIND } }] });
    const withInd = new Set(["refit_snapshot", "update_pair_dispatch", "end_predictor_cycle"]);
    const names = [
      "predict", "pred_init", "shell_elasticity", "tet_elasticity",
      "contact_vt", "contact_ee", "vertex_grad", "rms_finalize",
      "nn_encode_norm1", "nn_csr_mean", "nn_block_and_heads", "nn_scale_head", "propose",
      "dat_vt", "dat_ee", "dat_apply", "dat_apply_predictor", "finish", "damp_velocity",
      "refit_snapshot", "query_vt", "query_ee", "update_pair_dispatch", "end_predictor_cycle",
    ];
    this.pipes = {};
    await Promise.all(names.map(async (name) => {
      this.pipes[name] = await device.createComputePipelineAsync({
        layout: withInd.has(name) ? layoutB : layoutA,
        compute: { module, entryPoint: name },
        label: name,
      });
    }));
  }

  /** positions / velocities: Float32Array(N * 3). Resets optimizer history and contact snapshot. */
  setState(positions, velocities) {
    const N = this.N;
    const v4 = (src) => {
      const out = new Float32Array(N * 4);
      for (let i = 0; i < N; i++) {
        out[4 * i] = src ? src[3 * i] : 0;
        out[4 * i + 1] = src ? src[3 * i + 1] : 0;
        out[4 * i + 2] = src ? src[3 * i + 2] : 0;
      }
      return out;
    };
    const q = this.device.queue;
    const X = v4(positions), V = v4(velocities);
    for (const k of ["X", "CAND", "REF", "TARGET", "INERT"]) q.writeBuffer(this.bD, this.D[k] * 16, X);
    q.writeBuffer(this.bD, this.D.V * 16, V);
    q.writeBuffer(this.bD, this.D.VP * 16, V);
    const zero = new Float32Array(N * 4);
    for (const k of ["LG", "LU", "GRAD", "DISP", "DIR", "PULL"]) q.writeBuffer(this.bD, this.D[k] * 16, zero);
    const ls = Math.log(this.meta.network?.initial_scale ?? 1e-4);
    q.writeBuffer(this.bD, this.D.SCAL * 16, new Float32Array([1, 0, 0, 0, ls, ls, ls, 0, 1e-4, 1e-4, 1e-4, 0]));
    q.writeBuffer(this.bAT, 0, new Uint32Array(4 * N + 16));
    q.writeBuffer(this.bAT, this.A.REFRESH * 4, new Uint32Array([1]));
    q.writeBuffer(this.bIND, 0, new Uint32Array(24));
    this.time = 0;
    this.steps = 0;
    this.iterDone = 0;
    this.pull = null;
    this.grabVertex = 0xffffffff;
    this.positionVersion++;
    this.#writeParams();
  }

  #writeParams() {
    const p = this.pull;
    const d = this.damping;
    // Map damping level [0, 0.5, 2, 6] to official NeDO variational + 1-ring relative + micro-settling presets
    let massDamp = 0, relDamp = 0, sleepSpeed = 0, sleepFactor = 1;
    if (d > 4) {
      massDamp = 3.2; relDamp = this.isTet ? 0.18 : 0.12; sleepSpeed = this.isTet ? 0.075 : 0.06; sleepFactor = this.isTet ? 0.55 : 0.65;
    } else if (d > 1) {
      massDamp = 1.8; relDamp = this.isTet ? 0.12 : 0.08; sleepSpeed = this.isTet ? 0.07 : 0.055; sleepFactor = this.isTet ? 0.62 : 0.72;
    } else if (d > 0) {
      massDamp = 0.9; relDamp = this.isTet ? 0.075 : 0.045; sleepSpeed = this.isTet ? 0.065 : 0.05; sleepFactor = this.isTet ? 0.70 : 0.78;
    }
    const velScale = this.dt;
    this.device.queue.writeBuffer(this.bU, 0, new Float32Array([
      velScale, this.pullStiffness, p ? 1 : 0, p ? p.speed * this.dt : 0,
      p ? p.goal[0] : 0, p ? p.goal[1] : 0, p ? p.goal[2] : 0, massDamp,
      relDamp, sleepSpeed, sleepFactor, 0,
    ]));
  }

  setPull(ids, weights, offsets, target, speed = 4.0, anchorVertex = 0xffffffff) {
    const N = this.N;
    const data = new Float32Array(N * 4);
    for (let k = 0; k < ids.length; k++) {
      const id = ids[k];
      data[4 * id] = offsets[3 * k];
      data[4 * id + 1] = offsets[3 * k + 1];
      data[4 * id + 2] = offsets[3 * k + 2];
      data[4 * id + 3] = weights[k];
    }
    this.device.queue.writeBuffer(this.bD, this.D.PULL * 16, data);
    this.device.queue.writeBuffer(this.bD, (this.D.SCAL + 4) * 16, new Float32Array([target[0], target[1], target[2], 0]));
    this.pull = { goal: [...target], speed };
    this.grabVertex = anchorVertex;
    this.#writeParams();
  }

  movePull(goal) {
    if (!this.pull) return;
    this.pull.goal = [...goal];
    this.#writeParams();
  }

  clearPull() {
    if (!this.pull) return;
    this.pull = null;
    this.grabVertex = 0xffffffff;
    this.device.queue.writeBuffer(this.bD, this.D.PULL * 16, new Float32Array(this.N * 4));
    this.#writeParams();
  }

  setDamping(rate) {
    this.damping = rate;
    this.#writeParams();
  }

  // ---------------------------------------------------------------------------------- stepping
  #dispatch(pass, name, count) {
    pass.setPipeline(this.pipes[name]);
    pass.dispatchWorkgroups(count);
  }

  #indirect(pass, name, slot) {
    pass.setPipeline(this.pipes[name]);
    pass.dispatchWorkgroupsIndirect(this.bIND, slot * 4);
  }

  #detectIfFlagged(pass, endPredictor = false) {
    pass.setBindGroup(1, this.bg1);
    this.#dispatch(pass, "refit_snapshot", this.refitWgs);
    this.#indirect(pass, "query_vt", IND_QVT);
    this.#indirect(pass, "query_ee", IND_QEE);
    pass.setBindGroup(1, this.bg1);
    this.#dispatch(pass, endPredictor ? "end_predictor_cycle" : "update_pair_dispatch", 1);
  }

  #encodePredictor(pass) {
    const nv = Math.ceil(this.N / WG);
    this.#dispatch(pass, "predict", nv);
    this.#detectIfFlagged(pass, false);
    this.#indirect(pass, "dat_vt", IND_VT);
    this.#indirect(pass, "dat_ee", IND_EE);
    this.#dispatch(pass, "dat_apply_predictor", nv);
    // Up to 8 indirect predictor cycles (0 workgroups once no vertex hits DAT_RADIUS)
    for (let k = 1; k < 8; k++) {
      this.#detectIfFlagged(pass, true);
      this.#indirect(pass, "pred_init", IND_PRED_V);
      this.#indirect(pass, "dat_vt", IND_PRED_VT);
      this.#indirect(pass, "dat_ee", IND_PRED_EE);
      this.#indirect(pass, "dat_apply_predictor", IND_PRED_V);
    }
  }

  #encodeIteration(pass) {
    const N = this.N;
    const nv = Math.ceil(N / WG);
    const tiles = Math.ceil(N / 16);
    const csrGroups = Math.ceil(N / 4);
    this.#detectIfFlagged(pass, false);
    if (this.isTet) {
      if (this.meta.numTets > 0) this.#dispatch(pass, "tet_elasticity", Math.ceil(this.meta.numTets / WG));
    } else {
      const nEl = this.meta.numFaces + this.meta.numHinges;
      if (nEl > 0) this.#dispatch(pass, "shell_elasticity", Math.ceil(nEl / WG));
    }
    this.#indirect(pass, "contact_vt", IND_VT);
    this.#indirect(pass, "contact_ee", IND_EE);
    this.#dispatch(pass, "vertex_grad", nv);
    this.#dispatch(pass, "rms_finalize", 1);
    this.#dispatch(pass, "nn_encode_norm1", tiles);
    this.#dispatch(pass, "nn_csr_mean", csrGroups);
    this.#dispatch(pass, "nn_block_and_heads", tiles);
    this.#dispatch(pass, "nn_scale_head", 1);
    this.#dispatch(pass, "propose", nv);
    this.#indirect(pass, "dat_vt", IND_VT);
    this.#indirect(pass, "dat_ee", IND_EE);
    this.#dispatch(pass, "dat_apply", nv);
  }

  /**
   * Advance up to `iterBudget` NeDO iterations and at most `maxSteps` complete steps in one command buffer.
   * Supports splitting a step across submits on slower GPUs so UI & camera orbit stay 60/120fps.
   * Zero CPU readback unless `onPositions` is explicitly provided (fallback for WebGL renderer).
   */
  advanceSteps(iterBudget, maxSteps = 4, onPositions = null) {
    const nv = Math.ceil(this.N / WG);
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setBindGroup(0, this.bg0);

    let iterationsRun = 0;
    let stepsCompleted = 0;
    while (iterationsRun < iterBudget && stepsCompleted < maxSteps) {
      if (this.iterDone === 0) this.#encodePredictor(pass);
      const run = Math.min(iterBudget - iterationsRun, Math.max(1, this.iterations - this.iterDone));
      for (let it = 0; it < run; it++) this.#encodeIteration(pass);
      this.iterDone += run;
      iterationsRun += run;
      if (this.iterDone >= this.iterations) {
        this.#detectIfFlagged(pass, false);
        this.#dispatch(pass, "finish", nv);
        if (this.damping > 0) this.#dispatch(pass, "damp_velocity", nv);
        this.iterDone = 0;
        stepsCompleted++;
        this.steps++;
        this.time += this.dt;
        this.positionVersion++;
      }
    }
    pass.end();

    const slot = (onPositions && stepsCompleted > 0) ? this.ring.find((r) => !r.busy) : null;
    if (slot) {
      slot.busy = true;
      enc.copyBufferToBuffer(this.bD, this.D.X * 16, slot.buf, 0, this.N * 16);
    }
    this.device.queue.submit([enc.finish()]);
    if (slot) {
      const steps = this.steps, N = this.N;
      slot.buf.mapAsync(GPUMapMode.READ).then(() => {
        const src = new Float32Array(slot.buf.getMappedRange());
        const out = new Float32Array(N * 3);
        for (let i = 0; i < N; i++) { out[3 * i] = src[4 * i]; out[3 * i + 1] = src[4 * i + 1]; out[3 * i + 2] = src[4 * i + 2]; }
        slot.buf.unmap();
        slot.busy = false;
        onPositions(out, steps);
      }).catch(() => { slot.busy = false; });
    }
    return { stepsCompleted, iterationsRun };
  }

  /** Legacy whole-step helper (kept for compatibility). */
  step(count = 1, _finish = true, onPositions = null) {
    return this.advanceSteps(count * this.iterations, count, onPositions);
  }

  /** On-demand position readback (called only once on pointerdown to pick a vertex!). */
  async readPositions() {
    if (this.reading) return null;
    this.reading = true;
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.bD, this.D.X * 16, this.readBuf, 0, this.N * 16);
    this.device.queue.submit([enc.finish()]);
    try {
      await this.readBuf.mapAsync(GPUMapMode.READ);
      const src = new Float32Array(this.readBuf.getMappedRange());
      const out = new Float32Array(this.N * 3);
      for (let i = 0; i < this.N; i++) { out[3 * i] = src[4 * i]; out[3 * i + 1] = src[4 * i + 1]; out[3 * i + 2] = src[4 * i + 2]; }
      this.readBuf.unmap();
      return out;
    } finally {
      this.reading = false;
    }
  }

  async readStats() {
    if (this.statReading) return null;
    this.statReading = true;
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.bAT, this.A.VTCOUNT * 4, this.statBuf, 0, 16);
    enc.copyBufferToBuffer(this.bD, this.D.SCAL * 16, this.statBuf, 16, 48);
    this.device.queue.submit([enc.finish()]);
    try {
      await this.statBuf.mapAsync(GPUMapMode.READ);
      const u = new Uint32Array(this.statBuf.getMappedRange().slice(0));
      this.statBuf.unmap();
      const f = new Float32Array(u.buffer);
      return {
        vt: Math.min(u[0], this.capVT), ee: Math.min(u[1], this.capEE),
        vtOverflow: u[0] > this.capVT, eeOverflow: u[1] > this.capEE,
        detections: u[3], rms: f[4], logScale: [f[8], f[9], f[10]], scale: [f[12], f[13], f[14]],
      };
    } finally {
      this.statReading = false;
    }
  }

  destroy() {
    for (const b of [
      this.bST, this.bWT, this.bD, this.bHB, this.bAT, this.bPL, this.bBVH, this.bU, this.bIND,
      this.readBuf, this.statBuf, ...this.ring.map((r) => r.buf),
    ]) b.destroy();
  }
}
