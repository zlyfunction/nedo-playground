// NeDO on WebGPU: the learned optimizer of "NeDO: Neural Deformable Optimizer" stepping cloth and
// soft bodies live in the browser, so that a pull of the pointer is solved by the network itself.
//
// This is a port of the open reference implementation (github.com/zhojyu/nedo, Apache-2.0) to WGSL:
//   * the incremental potential and its analytic gradient: inertia, gravity, body contact with
//     friction, StVK-like membrane + dihedral bending for cloth, Stable Neo-Hookean tetrahedra,
//     cloth self contact (vertex-triangle and edge-edge) with friction, and the pull (an attachment
//     energy between the grabbed vertices and the pointer)
//   * the 114K-parameter graph optimizer: input encoder, one mean-aggregation graph block, the
//     direction head and the global log-step-size controller
//   * DAT (divide and truncate): every proposed update is truncated against separating planes of
//     the vertex-triangle and edge-edge pairs near the snapshot, so meshes never pass through each
//     other; a spatial-hash detector refreshes the snapshot when a vertex leaves its budget
//
// A step is encoded into one command buffer and never waits for the GPU: snapshot refreshes are
// indirect dispatches whose sizes the GPU writes itself. The page reads the positions back
// asynchronously for drawing.
//
//   const sim = await NedoGPU.create(device, await loadPack(url), await loadPack(weightsUrl));
//   sim.setState(positions, velocities);
//   sim.step(10);                                    // 10 steps of 1/300 s
//   const x = await sim.readPositions();             // Float32Array(N * 3), or null if one is in flight

export async function loadPack(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  let buf = await res.arrayBuffer();
  const head = new Uint8Array(buf, 0, 2);
  if (head[0] === 0x1f && head[1] === 0x8b) {
    // gzip on disk (a server may also have decoded it already, hence the magic-number check)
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

const TABLE = 32768; // spatial hash cells
const WG = 64;
const TILE = 8; // vertices per workgroup in the network kernels

// ------------------------------------------------------------------------------------------ WGSL
function collidersWGSL(colliders) {
  // body_query(p, s) -> closest point on collider s and its outward normal (static bodies)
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
// solid capped cylinder: axis through c, radius r, axial coordinate dot(p, axis) in [a0, a1]
fn cyl_query(p: vec3f, c: vec3f, axis: vec3f, r: f32, a0: f32, a1: f32) -> BodyHit {
  let h = dot(p, axis);
  let rel = (p - c) - dot(p - c, axis) * axis;
  let rl = length(rel);
  var rd = vec3f(1.0, 0.0, 0.0);
  if (abs(axis.x) > 0.5) { rd = vec3f(0.0, 0.0, 1.0); }
  if (rl > 1e-9) { rd = rel / rl; }
  let foot = c - dot(c, axis) * axis; // the axis point with axial coordinate 0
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
  return /* wgsl */ `
${consts}
struct Params {
  vel_scale: f32,   // dt * exp(-damping * dt)
  pull_alpha: f32,  // attachment stiffness in units of m / dt^2
  pull_on: f32,
  pad0: f32,
  pull_target: vec4f,
};

@group(0) @binding(0) var<storage, read> ST: array<u32>;
@group(0) @binding(1) var<storage, read> WT: array<f32>;
@group(0) @binding(2) var<storage, read_write> D: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> HB: array<f32>;
@group(0) @binding(4) var<storage, read_write> AT: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> PL: array<u32>;
@group(0) @binding(6) var<uniform> P: Params;
@group(1) @binding(0) var<storage, read_write> IND: array<u32>;

fn sf(i: u32) -> f32 { return bitcast<f32>(ST[i]); }
fn rest(i: u32) -> vec3f { return vec3f(sf(S_REST + 3u * i), sf(S_REST + 3u * i + 1u), sf(S_REST + 3u * i + 2u)); }
fn pinned(i: u32) -> bool { return ST[S_PIN + i] != 0u; }
fn mass(i: u32) -> f32 { return sf(S_MASS + i); }
fn cand(i: u32) -> vec3f { return D[D_CAND + i].xyz; }
fn xpos(i: u32) -> vec3f { return D[D_X + i].xyz; }
fn safe_tanh(x: f32) -> f32 { return tanh(clamp(x, -15.0, 15.0)); }
fn soft_clip(x: f32) -> f32 { return 10.0 * safe_tanh(x / 10.0); }
fn silu(x: f32) -> f32 { return x / (1.0 + exp(-clamp(x, -80.0, 80.0))); }
fn erf_approx(x: f32) -> f32 {
  // Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7)
  let s = sign(x); let a = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
  return s * y;
}
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + erf_approx(x * 0.70710678118654752)); }
fn lensq(v: vec3f) -> f32 { return dot(v, v); }
fn maxc(v: vec3f) -> f32 { return max(v.x, max(v.y, v.z)); }

// fixed-point accumulation of contact gradients (WGSL has no float atomics)
fn add_grad(i: u32, g: vec3f) {
  let q = clamp(g * CG_SCALE, vec3f(-2.0e9), vec3f(2.0e9));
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

struct Load { value: f32, load: f32 };
fn contact_potential(distance: f32, radius: f32, stiffness: f32) -> Load {
  let pen = max(radius - distance, 0.0);
  let load = stiffness * (pen / radius) * pen;
  return Load(load * pen / 3.0, load);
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

struct G2 { g1: vec3f, g2: vec3f };
fn stretching_grad(f: u32, a: vec3f, b: vec3f) -> G2 {
  let dm00 = sf(S_DM + 4u * f); let dm01 = sf(S_DM + 4u * f + 1u);
  let dm10 = sf(S_DM + 4u * f + 2u); let dm11 = sf(S_DM + 4u * f + 3u);
  let area = sf(S_AREA + f);
  let f0 = a * dm00 + b * dm10; let f1 = a * dm01 + b * dm11;
  let cr = cross(f0, f1);
  let det = dot(cr, cr);
  let ratio = sqrt(max(det, 1e-20));
  var deriv = (BULK * (ratio - 1.0) - MU) / (2.0 * ratio);
  if (det < 1e-20) { deriv = SLOPE; }
  let p0 = area * (MU * f0 + 2.0 * deriv * cross(f1, cr));
  let p1 = area * (MU * f1 + 2.0 * deriv * cross(cr, f0));
  return G2(p0 * dm00 + p1 * dm01, p0 * dm10 + p1 * dm11);
}

// some drivers' atan2 is inaccurate near y = 0 (seen on SwiftShader); this one is exact enough everywhere
fn atan2_robust(y: f32, x: f32) -> f32 {
  if (x > 0.0) { return atan(y / x); }
  if (x < 0.0) { return atan(y / x) + select(-3.14159265358979, 3.14159265358979, y >= 0.0); }
  return select(-1.5707963267949, 1.5707963267949, y >= 0.0);
}

fn normal_derivative(normal: vec3f, len: f32, g: vec3f) -> vec3f { return (g - normal * dot(normal, g)) / len; }

fn bending_grad(h: u32, corner: u32) -> vec3f {
  let x0 = cand(ST[S_HINGES + 4u * h]); let x1 = cand(ST[S_HINGES + 4u * h + 1u]);
  let x2 = cand(ST[S_HINGES + 4u * h + 2u]); let x3 = cand(ST[S_HINGES + 4u * h + 3u]);
  let weight = sf(S_BENDW + h);
  let a = x2 - x0; let b = x3 - x0; let c = x3 - x1; let d = x2 - x1;
  let first = cross(a, b); let second = cross(c, d); let edge = x3 - x2;
  let al = length(first); let bl = length(second); let el = length(edge);
  if (al < 1e-6 || bl < 1e-6 || el < 1e-6) { return vec3f(0.0); }
  let n1 = first / al; let n2 = second / bl; let tangent = edge / el;
  let cr = cross(n1, n2);
  let cosine = dot(n1, n2); let sine = dot(tangent, cr);
  let angle = atan2_robust(sine, cosine);
  let scale = weight * angle / (cosine * cosine + sine * sine);
  let dc = -sine * scale; let ds = cosine * scale;
  let g1 = normal_derivative(n1, al, dc * n2 + ds * cross(n2, tangent));
  let g2 = normal_derivative(n2, bl, dc * n1 + ds * cross(tangent, n1));
  let ge = normal_derivative(tangent, el, ds * cr);
  let ga = cross(b, g1); let gb = cross(g1, a); let gc = cross(d, g2); let gd = cross(g2, c);
  if (corner == 0u) { return -ga - gb; }
  if (corner == 1u) { return -gc - gd; }
  if (corner == 2u) { return ga + gd - ge; }
  return gb + gc + ge;
}

fn tet_grad(t: u32, corner: u32) -> vec3f {
  let i = ST[S_TETS + 4u * t]; let j = ST[S_TETS + 4u * t + 1u];
  let k = ST[S_TETS + 4u * t + 2u]; let l = ST[S_TETS + 4u * t + 3u];
  let xi = cand(i);
  let e0 = cand(j) - xi; let e1 = cand(k) - xi; let e2 = cand(l) - xi;
  var dm: array<f32, 9>;
  for (var q = 0u; q < 9u; q++) { dm[q] = sf(S_TETDM + 9u * t + q); }
  // F = [e0 e1 e2] * Dm  ->  column a of F = sum_b e_b * Dm[b][a]
  let f0 = e0 * dm[0] + e1 * dm[3] + e2 * dm[6];
  let f1 = e0 * dm[1] + e1 * dm[4] + e2 * dm[7];
  let f2 = e0 * dm[2] + e1 * dm[5] + e2 * dm[8];
  let c0 = cross(f1, f2); let c1 = cross(f2, f0); let c2 = cross(f0, f1);
  let pressure = LAM * (dot(f0, c0) - 1.0 - MU / LAM);
  let vol = sf(S_TETVOL + t);
  let p0 = MU * f0 + pressure * c0; let p1 = MU * f1 + pressure * c1; let p2 = MU * f2 + pressure * c2;
  // h = vol * P * Dm^T -> column a of h = sum_b P_b * Dm[a][b]
  let gj = vol * (p0 * dm[0] + p1 * dm[1] + p2 * dm[2]);
  let gk = vol * (p0 * dm[3] + p1 * dm[4] + p2 * dm[5]);
  let gl = vol * (p0 * dm[6] + p1 * dm[7] + p2 * dm[8]);
  if (corner == 0u) { return -(gj + gk + gl); }
  if (corner == 1u) { return gj; }
  if (corner == 2u) { return gk; }
  return gl;
}

// ------------------------------------------------------------------------------ step start
@compute @workgroup_size(${WG})
fn predict(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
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
  for (var s = 0u; s < NC; s++) {
    let hit = body_query(x, s);
    D[D_BODY + 2u * (i * NC + s)] = vec4f(hit.p, 0.0);
    D[D_BODY + 2u * (i * NC + s) + 1u] = vec4f(hit.n, 0.0);
  }
}

// DAT init: proposal in D_PROP, origin = candidate (or x at the start of the step)
@compute @workgroup_size(${WG})
fn dat_init(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= NV) { return; }
  D[D_DISP + i] = vec4f(D[D_PROP + i].xyz - cand(i), 0.0);
  atomicStore(&AT[A_FRAC + i], bitcast<u32>(1.0));
}

@compute @workgroup_size(${WG})
fn copy_x_to_cand(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= NV) { return; }
  D[D_CAND + i] = D[D_X + i];
  D[D_PROP + i] = D[D_TARGET + i];
}

// later predictor rounds run only when the previous round refreshed the snapshot (as NeDO's prepare)
@compute @workgroup_size(${WG})
fn pred_init(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= NV) { return; }
  D[D_PROP + i] = D[D_TARGET + i];
  D[D_DISP + i] = vec4f(D[D_TARGET + i].xyz - cand(i), 0.0);
  atomicStore(&AT[A_FRAC + i], bitcast<u32>(1.0));
}

@compute @workgroup_size(1)
fn round_clear() { atomicStore(&AT[A_ROUND], 0u); }

@compute @workgroup_size(1)
fn pred_args() {
  let on = atomicLoad(&AT[A_ROUND]) != 0u;
  IND[24u] = select(0u, (NV + ${WG - 1}u) / ${WG}u, on); IND[25u] = 1u; IND[26u] = 1u;
  IND[27u] = select(0u, IND[18u], on); IND[28u] = 1u; IND[29u] = 1u;
  IND[30u] = select(0u, IND[21u], on); IND[31u] = 1u; IND[32u] = 1u;
}

// ------------------------------------------------------------------------------ gradient
fn vt_pair_force(v: u32, f: u32, radius: f32, stiffness: f32, friction: f32) {
  let ids = vec4u(v, ST[S_FACES + 3u * f], ST[S_FACES + 3u * f + 1u], ST[S_FACES + 3u * f + 2u]);
  let p = cand(ids.x); let a = cand(ids.y); let b = cand(ids.z); let c = cand(ids.w);
  let lo = min(a, min(b, c)); let hi = max(a, max(b, c));
  let gap = max(max(lo - p, p - hi), vec3f(0.0));
  if (dot(gap, gap) > radius * radius) { return; }
  let cl = triangle_closest_point(a, b, c, p);
  let sep = p - cl.p;
  let w = vec4f(1.0, -cl.bary.x, -cl.bary.y, -cl.bary.z);
  scatter_contact(sep, ids, w, radius, stiffness, friction);
}

fn ee_pair_force(ea: u32, eb: u32, radius: f32, stiffness: f32, friction: f32) {
  let ids = vec4u(ST[S_EDGES + 2u * ea], ST[S_EDGES + 2u * ea + 1u], ST[S_EDGES + 2u * eb], ST[S_EDGES + 2u * eb + 1u]);
  let a = cand(ids.x); let b = cand(ids.y); let c = cand(ids.z); let d = cand(ids.w);
  let gap = max(max(min(a, b) - max(c, d), min(c, d) - max(a, b)), vec3f(0.0));
  if (dot(gap, gap) > radius * radius) { return; }
  let st = closest_point_edge_edge(a, b, c, d, EDGE_EPS);
  let sep = (a + st.x * (b - a)) - (c + st.y * (d - c));
  let w = vec4f(1.0 - st.x, st.x, st.y - 1.0, -st.y);
  scatter_contact(sep, ids, w, radius, stiffness, friction);
}

fn scatter_contact(sep: vec3f, ids: vec4u, w: vec4f, radius: f32, stiffness: f32, friction: f32) {
  let distance = length(sep);
  if (!(distance < radius)) { return; } // also rejects NaN
  var ld = contact_potential(distance, radius, stiffness);
  var normal = vec3f(0.0);
  if (distance > 0.0) { normal = sep / distance; } else { ld.load = 0.0; }
  var relative = vec3f(0.0);
  for (var k = 0u; k < 4u; k++) { relative += w[k] * (cand(ids[k]) - xpos(ids[k])); }
  let slip = friction_grad(relative, normal, friction * ld.load, FRICTION_EPS);
  let force = -ld.load * normal + slip;
  for (var k = 0u; k < 4u; k++) { add_grad(ids[k], w[k] * force); }
}

@compute @workgroup_size(${WG})
fn contact_vt(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  let count = min(atomicLoad(&AT[A_VTCOUNT]), CAP_VT);
  if (k >= count) { return; }
  vt_pair_force(PL[P_VT + 2u * k], PL[P_VT + 2u * k + 1u], CLOTH_RADIUS, CLOTH_K, CLOTH_FRICTION);
}

@compute @workgroup_size(${WG})
fn contact_ee(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  let count = min(atomicLoad(&AT[A_EECOUNT]), CAP_EE);
  if (k >= count) { return; }
  ee_pair_force(PL[P_EE + 2u * k], PL[P_EE + 2u * k + 1u], CLOTH_RADIUS, CLOTH_K, CLOTH_FRICTION);
}

var<workgroup> red: array<f32, ${WG}>;

@compute @workgroup_size(${WG})
fn vertex_grad(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid: vec3u,
               @builtin(workgroup_id) wid: vec3u) {
  let i = gid.x;
  var sq = 0.0;
  if (i < NV) {
    let x = cand(i); let x0 = xpos(i); let m = mass(i);
    var g = m * (x - D[D_INERT + i].xyz) / (DT * DT);
    g.y += GRAVITY * m;
    for (var s = 0u; s < NC; s++) {
      let bp = D[D_BODY + 2u * (i * NC + s)].xyz; let bn = D[D_BODY + 2u * (i * NC + s) + 1u].xyz;
      let ld = contact_potential(dot(x - bp, bn), BODY_RADIUS, BODY_K);
      if (ld.load > 0.0) {
        g -= ld.load * bn;
        g += friction_grad(x - x0, bn, BODY_FRICTION * ld.load, FRICTION_EPS);
      }
    }
    // elasticity, gathered over the incident elements
    let e0 = ST[S_INCEPTR + i]; let e1 = ST[S_INCEPTR + i + 1u];
    for (var e = e0; e < e1; e++) {
      let code = ST[S_INCE + e];
      let el = code >> 2u; let corner = code & 3u;
      if (IS_TET) {
        g += tet_grad(el, corner);
      } else {
        let fi = ST[S_FACES + 3u * el]; let fj = ST[S_FACES + 3u * el + 1u]; let fk = ST[S_FACES + 3u * el + 2u];
        let xi = cand(fi);
        let gg = stretching_grad(el, cand(fj) - xi, cand(fk) - xi);
        if (corner == 0u) { g += -gg.g1 - gg.g2; } else if (corner == 1u) { g += gg.g1; } else { g += gg.g2; }
      }
    }
    if (!IS_TET) {
      let h0 = ST[S_INCHPTR + i]; let h1 = ST[S_INCHPTR + i + 1u];
      for (var h = h0; h < h1; h++) {
        let code = ST[S_INCH + h];
        g += bending_grad(code >> 2u, code & 3u);
      }
    }
    // self contact (accumulated by contact_vt / contact_ee), then cleared for the next iteration
    let cx = bitcast<i32>(atomicExchange(&AT[A_CG + 3u * i], 0u));
    let cy = bitcast<i32>(atomicExchange(&AT[A_CG + 3u * i + 1u], 0u));
    let cz = bitcast<i32>(atomicExchange(&AT[A_CG + 3u * i + 2u], 0u));
    g += vec3f(f32(cx), f32(cy), f32(cz)) / CG_SCALE;
    // the pull: attachment energy 0.5 * w * alpha * m / dt^2 * |x - (target + offset)|^2
    let pw = D[D_PULL + i];
    if (P.pull_on > 0.5 && pw.w > 0.0) {
      g += pw.w * P.pull_alpha * m / (DT * DT) * (x - (P.pull_target.xyz + pw.xyz));
    }
    if (pinned(i)) { g = vec3f(0.0); }
    D[D_GRAD + i] = vec4f(g, 0.0);
    sq = dot(g, g);
  }
  red[lid.x] = sq;
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s >>= 1u) {
    if (lid.x < s) { red[lid.x] += red[lid.x + s]; }
    workgroupBarrier();
  }
  if (lid.x == 0u) { D[D_PART + wid.x] = vec4f(red[0], 0.0, 0.0, 0.0); }
}

@compute @workgroup_size(${WG})
fn reduce_rms(@builtin(local_invocation_id) lid: vec3u) {
  var s = 0.0;
  for (var k = lid.x; k < NWG_V; k += ${WG}u) { s += D[D_PART + k].x; }
  red[lid.x] = s;
  workgroupBarrier();
  for (var h = ${WG / 2}u; h > 0u; h >>= 1u) {
    if (lid.x < h) { red[lid.x] += red[lid.x + h]; }
    workgroupBarrier();
  }
  if (lid.x == 0u) {
    let rms = max(sqrt(red[0] / f32(FREE_COUNT)), 1e-30);
    var sc = D[D_SCAL];
    sc.x = rms;
    D[D_SCAL] = sc;
  }
}

// ------------------------------------------------------------------------------ network
var<workgroup> s0: array<f32, ${TILE * 96}>;
var<workgroup> s1: array<f32, ${TILE * 96}>;
var<workgroup> big: array<f32, ${TILE * 192}>;
var<workgroup> stats: array<vec2f, ${TILE}>;

fn layer_norm_stats(src: u32, lid: u32) {
  // src 0: s0, 1: s1 ; threads 0..TILE-1 compute mean and 1/std of one vertex each
  if (lid < ${TILE}u) {
    var mean = 0.0;
    for (var c = 0u; c < 96u; c++) { mean += select(s0[lid * 96u + c], s1[lid * 96u + c], src == 1u); }
    mean /= 96.0;
    var var_ = 0.0;
    for (var c = 0u; c < 96u; c++) {
      let d = select(s0[lid * 96u + c], s1[lid * 96u + c], src == 1u) - mean;
      var_ += d * d;
    }
    stats[lid] = vec2f(mean, inverseSqrt(var_ / 96.0 + 1e-5));
  }
}

@compute @workgroup_size(96)
fn nn_encode(@builtin(local_invocation_id) lid3: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let lid = lid3.x;
  let base = wid.x * ${TILE}u;
  // features: soft_clip(g / rms), soft_clip(last_g / rms), soft_clip(last_update / exp(log_scale))
  let sc = D[D_SCAL];
  let ls = D[D_SCAL + 1u].xyz;
  if (lid < ${TILE * 9}u) {
    let t = lid / 9u; let k = lid % 9u; let v = base + t;
    var f = 0.0;
    if (v < NV) {
      let comp = k % 3u;
      if (k < 3u) { f = soft_clip(D[D_GRAD + v][comp] / sc.x); }
      else if (!pinned(v)) {
        if (k < 6u) { f = soft_clip(D[D_LG + v][comp] / sc.x); }
        else { f = soft_clip(D[D_LU + v][comp] / max(exp(ls[comp]), 1e-37)); }
      }
    }
    big[t * 9u + k] = f;
  }
  workgroupBarrier();
  // hidden = silu(W0 f + b0)
  for (var t = 0u; t < ${TILE}u; t++) {
    var acc = WT[W_ENC0B + lid];
    for (var k = 0u; k < 9u; k++) { acc += WT[W_ENC0W + k * 96u + lid] * big[t * 9u + k]; }
    s0[t * 96u + lid] = silu(acc);
  }
  workgroupBarrier();
  // h0 = W2 hidden + b2
  var acc: array<f32, ${TILE}>;
  for (var t = 0u; t < ${TILE}u; t++) { acc[t] = WT[W_ENC2B + lid]; }
  for (var j = 0u; j < 96u; j++) {
    let w = WT[W_ENC2W + j * 96u + lid];
    for (var t = 0u; t < ${TILE}u; t++) { acc[t] += w * s0[t * 96u + j]; }
  }
  for (var t = 0u; t < ${TILE}u; t++) {
    s1[t * 96u + lid] = acc[t];
    let v = base + t;
    if (v < NV) { HB[H_H0 + v * 96u + lid] = acc[t]; }
  }
  workgroupBarrier();
  layer_norm_stats(1u, lid);
  workgroupBarrier();
  let g = WT[W_N1W + lid]; let b = WT[W_N1B + lid];
  for (var t = 0u; t < ${TILE}u; t++) {
    let v = base + t;
    if (v < NV) { HB[H_N1 + v * 96u + lid] = (s1[t * 96u + lid] - stats[t].x) * stats[t].y * g + b; }
  }
}

@compute @workgroup_size(96)
fn nn_block(@builtin(local_invocation_id) lid3: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let lid = lid3.x;
  let base = wid.x * ${TILE}u;
  // 1. neighbour mean of norm1(h0) (self loop included)
  for (var t = 0u; t < ${TILE}u; t++) {
    let v = base + t;
    var m = 0.0;
    if (v < NV) {
      let a = ST[S_GRAPHPTR + v]; let e = ST[S_GRAPHPTR + v + 1u];
      for (var k = a; k < e; k++) { m += HB[H_N1 + ST[S_GRAPH + k] * 96u + lid]; }
      m /= f32(max(e - a, 1u));
    }
    s0[t * 96u + lid] = m;
  }
  workgroupBarrier();
  // 2. x = h0 + projection(mean)
  var acc: array<f32, ${TILE}>;
  for (var t = 0u; t < ${TILE}u; t++) {
    let v = min(base + t, NV - 1u);
    acc[t] = WT[W_PROJB + lid] + HB[H_H0 + v * 96u + lid];
  }
  for (var j = 0u; j < 96u; j++) {
    let w = WT[W_PROJW + j * 96u + lid];
    for (var t = 0u; t < ${TILE}u; t++) { acc[t] += w * s0[t * 96u + j]; }
  }
  for (var t = 0u; t < ${TILE}u; t++) { s1[t * 96u + lid] = acc[t]; }
  workgroupBarrier();
  // 3. y = norm2(x) -> s0
  layer_norm_stats(1u, lid);
  workgroupBarrier();
  {
    let g = WT[W_N2W + lid]; let b = WT[W_N2B + lid];
    for (var t = 0u; t < ${TILE}u; t++) { s0[t * 96u + lid] = (s1[t * 96u + lid] - stats[t].x) * stats[t].y * g + b; }
  }
  workgroupBarrier();
  // 4. x += W_m2 gelu(W_m0 y + b_m0) + b_m2, in two halves of 192 hidden channels
  for (var t = 0u; t < ${TILE}u; t++) { acc[t] = WT[W_M2B + lid]; }
  for (var hh = 0u; hh < 2u; hh++) {
    for (var q = 0u; q < 2u; q++) {
      let o = hh * 192u + q * 96u + lid;
      var h: array<f32, ${TILE}>;
      for (var t = 0u; t < ${TILE}u; t++) { h[t] = WT[W_M0B + o]; }
      for (var j = 0u; j < 96u; j++) {
        let w = WT[W_M0W + j * 384u + o];
        for (var t = 0u; t < ${TILE}u; t++) { h[t] += w * s0[t * 96u + j]; }
      }
      for (var t = 0u; t < ${TILE}u; t++) { big[t * 192u + q * 96u + lid] = gelu(h[t]); }
    }
    workgroupBarrier();
    for (var k = 0u; k < 192u; k++) {
      let w = WT[W_M2W + (hh * 192u + k) * 96u + lid];
      for (var t = 0u; t < ${TILE}u; t++) { acc[t] += w * big[t * 192u + k]; }
    }
    workgroupBarrier();
  }
  for (var t = 0u; t < ${TILE}u; t++) { s1[t * 96u + lid] += acc[t]; }
  workgroupBarrier();
  // 5. hn = output_norm(x) -> s0, stored for the pooled controller
  layer_norm_stats(1u, lid);
  workgroupBarrier();
  {
    let g = WT[W_ONW + lid]; let b = WT[W_ONB + lid];
    for (var t = 0u; t < ${TILE}u; t++) {
      let hn = (s1[t * 96u + lid] - stats[t].x) * stats[t].y * g + b;
      s0[t * 96u + lid] = hn;
      let v = base + t;
      if (v < NV) { HB[H_HN + v * 96u + lid] = hn; }
    }
  }
  workgroupBarrier();
  // 6. direction = tanh(W_d2 silu(W_d0 hn + b) + b)
  for (var t = 0u; t < ${TILE}u; t++) { acc[t] = WT[W_D0B + lid]; }
  for (var j = 0u; j < 96u; j++) {
    let w = WT[W_D0W + j * 96u + lid];
    for (var t = 0u; t < ${TILE}u; t++) { acc[t] += w * s0[t * 96u + j]; }
  }
  for (var t = 0u; t < ${TILE}u; t++) { big[t * 96u + lid] = silu(acc[t]); }
  workgroupBarrier();
  if (lid < ${TILE * 3}u) {
    let t = lid / 3u; let k = lid % 3u;
    var d = WT[W_D2B + k];
    for (var j = 0u; j < 96u; j++) { d += WT[W_D2W + k * 96u + j] * big[t * 96u + j]; }
    s1[t * 3u + k] = safe_tanh(d);
  }
  workgroupBarrier();
  if (lid < ${TILE}u) {
    let v = base + lid;
    if (v < NV) { D[D_DIR + v] = vec4f(s1[lid * 3u], s1[lid * 3u + 1u], s1[lid * 3u + 2u], 0.0); }
  }
}

// mean of output_norm(hidden) over all vertices: partial sums per workgroup of ${WG} vertices
@compute @workgroup_size(96)
fn nn_pool(@builtin(local_invocation_id) lid3: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let lid = lid3.x;
  var s = 0.0;
  let v0 = wid.x * ${WG}u;
  for (var v = v0; v < min(v0 + ${WG}u, NV); v++) { s += HB[H_HN + v * 96u + lid]; }
  HB[H_POOL + wid.x * 96u + lid] = s;
}

var<workgroup> pooled: array<f32, 96>;
var<workgroup> sh1: array<f32, 96>;

@compute @workgroup_size(96)
fn nn_controller(@builtin(local_invocation_id) lid3: vec3u) {
  let lid = lid3.x;
  var s = 0.0;
  for (var w = 0u; w < NWG_V; w++) { s += HB[H_POOL + w * 96u + lid]; }
  pooled[lid] = s / f32(NV);
  workgroupBarrier();
  var a = WT[W_S0B + lid];
  for (var j = 0u; j < 96u; j++) { a += WT[W_S0W + j * 96u + lid] * pooled[j]; }
  sh1[lid] = silu(a);
  workgroupBarrier();
  if (lid == 0u) {
    let ls = D[D_SCAL + 1u].xyz;
    var next = vec3f(0.0);
    for (var k = 0u; k < 3u; k++) {
      var o = WT[W_S2B + k];
      for (var j = 0u; j < 96u; j++) { o += WT[W_S2W + k * 96u + j] * sh1[j]; }
      let controller = 2.0 * safe_tanh(o / 2.0) - 1.0;
      next[k] = max(ls[k] + controller, MIN_LOG_SCALE);
    }
    D[D_SCAL + 2u] = vec4f(exp(next), 0.0);                 // step size of this update
    D[D_SCAL + 1u] = vec4f(min(next, vec3f(MAX_LOG_SCALE)), 0.0); // history keeps the DAT-capped scale
  }
}

@compute @workgroup_size(${WG})
fn propose(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= NV) { return; }
  let scale = D[D_SCAL + 2u].xyz;
  var p = cand(i) + scale * D[D_DIR + i].xyz;
  if (pinned(i)) { p = xpos(i); }
  D[D_PROP + i] = vec4f(p, 0.0);
  D[D_DISP + i] = vec4f(p - cand(i), 0.0);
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

// boxes padded by the motion of the step (DAT._expand_box): pairs whose boxes do not meet cannot collide
struct Box { lo: vec3f, hi: vec3f };
fn expand_box(lo: vec3f, hi: vec3f, motion: f32) -> Box {
  let scale = max(1.0, max(maxc(abs(lo)), maxc(abs(hi))));
  let extent = maxc(hi - lo);
  let pad = (motion + 24.0 * separation_eps(scale) + 0.01 * extent) * (1.0 / 0.94) + 1.0e-5 * scale;
  return Box(lo - vec3f(pad), hi + vec3f(pad));
}
fn boxes_separated(a: Box, b: Box) -> bool { return any(a.hi < b.lo) || any(b.hi < a.lo); }

fn clip_vertex(i: u32, pos: vec3f, delta: vec3f, n: vec3f, plane: vec3f, eps: f32) {
  let t = plane_truncation_t(pos, delta, n, plane, eps);
  if (t < 1.0) { atomicMin(&AT[A_FRAC + i], bitcast<u32>(t)); }
}

@compute @workgroup_size(${WG})
fn dat_vt(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  let count = min(atomicLoad(&AT[A_VTCOUNT]), CAP_VT);
  if (k >= count) { return; }
  let v = PL[P_VT + 2u * k]; let f = PL[P_VT + 2u * k + 1u];
  let t0 = ST[S_FACES + 3u * f]; let t1 = ST[S_FACES + 3u * f + 1u]; let t2 = ST[S_FACES + 3u * f + 2u];
  let dv = D[D_DISP + v].xyz; let d0 = D[D_DISP + t0].xyz; let d1 = D[D_DISP + t1].xyz; let d2 = D[D_DISP + t2].xyz;
  let pv = cand(v); let p0 = cand(t0); let p1 = cand(t1); let p2 = cand(t2);
  let vb = expand_box(pv, pv, length(dv));
  let fb = expand_box(min(p0, min(p1, p2)), max(p0, max(p1, p2)), sqrt(max(lensq(d0), max(lensq(d1), lensq(d2)))));
  if (boxes_separated(vb, fb)) { return; }
  if (lensq(dv) == 0.0 && lensq(d0) == 0.0 && lensq(d1) == 0.0 && lensq(d2) == 0.0) { return; }
  let eps = pair_eps(pv, p0, p1, p2);
  let sep = vt_separator(pv, p0, p1, p2, eps);
  if (sep.gap <= 0.0) { return; }
  let v_app = max(-dot(sep.n, dv), 0.0);
  let t_app = max(max(dot(sep.n, d0), dot(sep.n, d1)), max(dot(sep.n, d2), 0.0));
  let plane = division_plane(sep.n, sep.support, sep.gap, v_app, t_app, eps);
  clip_vertex(v, pv, dv, sep.n, plane, eps);
  clip_vertex(t0, p0, d0, -sep.n, plane, eps);
  clip_vertex(t1, p1, d1, -sep.n, plane, eps);
  clip_vertex(t2, p2, d2, -sep.n, plane, eps);
}

@compute @workgroup_size(${WG})
fn dat_ee(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  let count = min(atomicLoad(&AT[A_EECOUNT]), CAP_EE);
  if (k >= count) { return; }
  let ea = PL[P_EE + 2u * k]; let eb = PL[P_EE + 2u * k + 1u];
  let a0 = ST[S_EDGES + 2u * ea]; let a1 = ST[S_EDGES + 2u * ea + 1u];
  let b0 = ST[S_EDGES + 2u * eb]; let b1 = ST[S_EDGES + 2u * eb + 1u];
  let da0 = D[D_DISP + a0].xyz; let da1 = D[D_DISP + a1].xyz; let db0 = D[D_DISP + b0].xyz; let db1 = D[D_DISP + b1].xyz;
  let pa0 = cand(a0); let pa1 = cand(a1); let pb0 = cand(b0); let pb1 = cand(b1);
  let ab = expand_box(min(pa0, pa1), max(pa0, pa1), sqrt(max(lensq(da0), lensq(da1))));
  let bb = expand_box(min(pb0, pb1), max(pb0, pb1), sqrt(max(lensq(db0), lensq(db1))));
  if (boxes_separated(ab, bb)) { return; }
  if (lensq(da0) == 0.0 && lensq(da1) == 0.0 && lensq(db0) == 0.0 && lensq(db1) == 0.0) { return; }
  let eps = pair_eps(pa0, pa1, pb0, pb1);
  let sep = ee_separator(pa0, pa1, pb0, pb1, eps);
  if (sep.gap <= 0.0) { return; }
  let a_app = max(max(-dot(sep.n, da0), -dot(sep.n, da1)), 0.0);
  let b_app = max(max(dot(sep.n, db0), dot(sep.n, db1)), 0.0);
  let plane = division_plane(sep.n, sep.support, sep.gap, a_app, b_app, eps);
  clip_vertex(a0, pa0, da0, sep.n, plane, eps);
  clip_vertex(a1, pa1, da1, sep.n, plane, eps);
  clip_vertex(b0, pb0, db0, -sep.n, plane, eps);
  clip_vertex(b1, pb1, db1, -sep.n, plane, eps);
}

// apply the truncated displacement inside the budget sphere around the snapshot reference;
// history = (raw gradient, applied update); flags a snapshot refresh when a vertex reaches the budget
@compute @workgroup_size(${WG})
fn dat_apply(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= NV) { return; }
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
  let pos = point + direction * budget;
  if (budget < 1.0 || length(pos - reference) >= DAT_RADIUS * (1.0 - 1e-6)) { atomicMax(&AT[A_REFRESH], 1u); }
  if (HISTORY_PASS != 0u) {
    D[D_LG + i] = D[D_GRAD + i];
    D[D_LU + i] = vec4f(pos - point, 0.0);
  }
  D[D_CAND + i] = vec4f(pos, 0.0);
}

@compute @workgroup_size(${WG})
fn dat_apply_predictor(@builtin(global_invocation_id) gid: vec3u) {
  // same as dat_apply without touching the history (the predictor of the step start)
  let i = gid.x;
  if (i >= NV) { return; }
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
  let pos = point + direction * budget;
  if (budget < 1.0 || length(pos - reference) >= DAT_RADIUS * (1.0 - 1e-6)) { atomicMax(&AT[A_REFRESH], 1u); }
  D[D_CAND + i] = vec4f(pos, 0.0);
}

@compute @workgroup_size(${WG})
fn finish(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= NV) { return; }
  let x = cand(i);
  D[D_VP + i] = D[D_V + i];
  D[D_V + i] = vec4f((x - xpos(i)) / DT, 0.0);
  D[D_X + i] = vec4f(x, 0.0);
}

// ------------------------------------------------------------------------------ detection
fn cell_of(p: vec3f) -> vec3i { return vec3i(floor(p / CELL)); }
fn hash_cell(c: vec3i) -> u32 {
  let h = (u32(c.x) * 73856093u) ^ (u32(c.y) * 19349663u) ^ (u32(c.z) * 83492791u);
  return h & ${TABLE - 1}u;
}
fn near_contains(a: u32, b: u32) -> bool {
  // is b within (filter_rings - 1) edge hops of a (sorted list, self included)
  var lo = ST[S_NEARPTR + a]; var hi = ST[S_NEARPTR + a + 1u];
  while (lo < hi) {
    let mid = (lo + hi) / 2u;
    let x = ST[S_NEAR + mid];
    if (x == b) { return true; }
    if (x < b) { lo = mid + 1u; } else { hi = mid; }
  }
  return false;
}
fn face_center(f: u32) -> vec3f {
  return (cand(ST[S_FACES + 3u * f]) + cand(ST[S_FACES + 3u * f + 1u]) + cand(ST[S_FACES + 3u * f + 2u])) / 3.0;
}
fn edge_center(e: u32) -> vec3f { return 0.5 * (cand(ST[S_EDGES + 2u * e]) + cand(ST[S_EDGES + 2u * e + 1u])); }

@compute @workgroup_size(1)
fn refresh_args() {
  let on = atomicLoad(&AT[A_REFRESH]) != 0u;
  var n = array<u32, 4>(max(${TABLE}u, NV), max(NF, NE), NS + NE, 1u);
  for (var k = 0u; k < 4u; k++) {
    var wgs = (n[k] + ${WG - 1}u) / ${WG}u;
    if (!on) { wgs = 0u; }
    IND[3u * k] = wgs; IND[3u * k + 1u] = 1u; IND[3u * k + 2u] = 1u;
  }
}

@compute @workgroup_size(${WG})
fn det_clear(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i < ${TABLE}u) { atomicStore(&AT[A_GF + i], 0u); atomicStore(&AT[A_GE + i], 0u); }
  if (i < NV) { D[D_REF + i] = D[D_CAND + i]; } // the new snapshot reference
  if (i == 0u) {
    atomicStore(&AT[A_VTCOUNT], 0u); atomicStore(&AT[A_EECOUNT], 0u);
    atomicStore(&AT[A_REFRESH], 0u); atomicAdd(&AT[A_DETECTS], 1u); atomicStore(&AT[A_ROUND], 1u);
  }
}

@compute @workgroup_size(${WG})
fn det_count(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  if (k < NF) { atomicAdd(&AT[A_GF + hash_cell(cell_of(face_center(k)))], 1u); }
  if (k < NE) { atomicAdd(&AT[A_GE + hash_cell(cell_of(edge_center(k)))], 1u); }
}

var<workgroup> scan_tmp: array<u32, ${WG}>;
@compute @workgroup_size(${WG})
fn det_scan(@builtin(local_invocation_id) lid3: vec3u) {
  let lid = lid3.x;
  let per = ${TABLE / WG}u;
  for (var which = 0u; which < 2u; which++) {
    let src = select(A_GF, A_GE, which == 1u);
    let dst = select(P_GFS, P_GES, which == 1u);
    let cur = select(A_GFC, A_GEC, which == 1u);
    var s = 0u;
    for (var k = 0u; k < per; k++) { s += atomicLoad(&AT[src + lid * per + k]); }
    scan_tmp[lid] = s;
    workgroupBarrier();
    if (lid == 0u) {
      var run = 0u;
      for (var k = 0u; k < ${WG}u; k++) { let c = scan_tmp[k]; scan_tmp[k] = run; run += c; }
    }
    workgroupBarrier();
    var run = scan_tmp[lid];
    for (var k = 0u; k < per; k++) {
      let cell = lid * per + k;
      PL[dst + cell] = run;
      atomicStore(&AT[cur + cell], run);
      run += atomicLoad(&AT[src + cell]);
    }
    if (lid == ${WG - 1}u) { PL[dst + ${TABLE}u] = run; }
    workgroupBarrier();
  }
}

@compute @workgroup_size(${WG})
fn det_fill(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  if (k < NF) {
    let slot = atomicAdd(&AT[A_GFC + hash_cell(cell_of(face_center(k)))], 1u);
    PL[P_GFI + slot] = k;
  }
  if (k < NE) {
    let slot = atomicAdd(&AT[A_GEC + hash_cell(cell_of(edge_center(k)))], 1u);
    PL[P_GEI + slot] = k;
  }
}

fn point_tri_dist2(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> f32 { return lensq(p - triangle_closest_point(a, b, c, p).p); }
fn edge_edge_dist2(a: vec3f, b: vec3f, c: vec3f, d: vec3f) -> f32 {
  let st = closest_point_edge_edge(a, b, c, d, EDGE_EPS);
  return lensq((a + st.x * (b - a)) - (c + st.y * (d - c)));
}

// one thread per surface vertex (vertex-triangle query) and per edge (edge-edge query)
@compute @workgroup_size(${WG})
fn det_pairs(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < NS) { det_vt(gid.x); } else if (gid.x < NS + NE) { det_ee(gid.x - NS); }
}

fn det_vt(v: u32) {
  let p = cand(v);
  let c0 = cell_of(p);
  let r2 = QUERY_RADIUS * QUERY_RADIUS;
  // a cell can hold faces of several hashed cells; visit each hash slot once
  var seen: array<u32, 27>; var nseen = 0u;
  for (var dz = -1; dz <= 1; dz++) { for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
    let h = hash_cell(c0 + vec3i(dx, dy, dz));
    var dup = false;
    for (var q = 0u; q < nseen; q++) { if (seen[q] == h) { dup = true; } }
    if (dup) { continue; }
    seen[nseen] = h; nseen++;
    let a = PL[P_GFS + h]; let b = PL[P_GFS + h + 1u];
    for (var k = a; k < b; k++) {
      let f = PL[P_GFI + k];
      let i0 = ST[S_FACES + 3u * f]; let i1 = ST[S_FACES + 3u * f + 1u]; let i2 = ST[S_FACES + 3u * f + 2u];
      if (near_contains(i0, v) || near_contains(i1, v) || near_contains(i2, v)) { continue; }
      if (point_tri_dist2(p, cand(i0), cand(i1), cand(i2)) >= r2) { continue; }
      if (REST_EXCLUSION > 0.0 && point_tri_dist2(rest(v), rest(i0), rest(i1), rest(i2)) < REST_EXCLUSION * REST_EXCLUSION) { continue; }
      let slot = atomicAdd(&AT[A_VTCOUNT], 1u);
      if (slot < CAP_VT) { PL[P_VT + 2u * slot] = v; PL[P_VT + 2u * slot + 1u] = f; }
    }
  }}}
}

fn det_ee(e: u32) {
  let a0 = ST[S_EDGES + 2u * e]; let a1 = ST[S_EDGES + 2u * e + 1u];
  let pa0 = cand(a0); let pa1 = cand(a1);
  let c0 = cell_of(0.5 * (pa0 + pa1));
  let r2 = QUERY_RADIUS * QUERY_RADIUS;
  var seen: array<u32, 27>; var nseen = 0u;
  for (var dz = -1; dz <= 1; dz++) { for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
    let h = hash_cell(c0 + vec3i(dx, dy, dz));
    var dup = false;
    for (var q = 0u; q < nseen; q++) { if (seen[q] == h) { dup = true; } }
    if (dup) { continue; }
    seen[nseen] = h; nseen++;
    let a = PL[P_GES + h]; let b = PL[P_GES + h + 1u];
    for (var k = a; k < b; k++) {
      let o = PL[P_GEI + k];
      if (o <= e) { continue; }
      let b0 = ST[S_EDGES + 2u * o]; let b1 = ST[S_EDGES + 2u * o + 1u];
      if (near_contains(a0, b0) || near_contains(a0, b1) || near_contains(a1, b0) || near_contains(a1, b1)) { continue; }
      if (edge_edge_dist2(pa0, pa1, cand(b0), cand(b1)) >= r2) { continue; }
      if (REST_EXCLUSION > 0.0 && edge_edge_dist2(rest(a0), rest(a1), rest(b0), rest(b1)) < REST_EXCLUSION * REST_EXCLUSION) { continue; }
      let slot = atomicAdd(&AT[A_EECOUNT], 1u);
      if (slot < CAP_EE) { PL[P_EE + 2u * slot] = e; PL[P_EE + 2u * slot + 1u] = o; }
    }
  }}}
}

@compute @workgroup_size(1)
fn pair_args() {
  let nvt = min(atomicLoad(&AT[A_VTCOUNT]), CAP_VT);
  let nee = min(atomicLoad(&AT[A_EECOUNT]), CAP_EE);
  IND[18u] = (nvt + ${WG - 1}u) / ${WG}u; IND[19u] = 1u; IND[20u] = 1u;
  IND[21u] = (nee + ${WG - 1}u) / ${WG}u; IND[22u] = 1u; IND[23u] = 1u;
}
`;
}

// indirect argument slots (in u32 words)
const IND_CLEAR = 0, IND_PRIMS = 3, IND_QUERY = 6, IND_ONE = 9, IND_VT = 18, IND_EE = 21, IND_PRED = 24;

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
    const N = meta.numVerts;
    this.N = N;
    this.iterations = options.iterations ?? meta.live.iterations ?? 5;
    this.dt = meta.physics.dt;
    this.damping = options.damping ?? 0; // 1/s
    this.pullAlpha = options.pullAlpha ?? meta.live.pullAlpha ?? 0.1;
    this.time = 0;
    this.steps = 0;
    const capVT = Math.max(4096, (options.vtPerVertex ?? 40) * meta.numSurface);
    const capEE = Math.max(4096, (options.eePerEdge ?? 32) * meta.numEdges);

    // ---- static buffer: every geometry table packed into one u32 array
    const order = ["rest", "mass", "pinned", "faces", "edges", "hinges", "bendW", "dm", "area", "tets", "tetDm", "tetVol",
      "incEPtr", "incE", "incHPtr", "incH", "graphPtr", "graph", "nearPtr", "near"];
    const S = {};
    let words = 0;
    for (const k of order) { S[k] = words; words += arrays[k] ? arrays[k].length : 0; }
    const st = new Uint32Array(Math.max(words, 4));
    for (const k of order) if (arrays[k]) st.set(new Uint32Array(arrays[k].buffer, arrays[k].byteOffset, arrays[k].length), S[k]);

    // ---- weights
    const W = {};
    let wwords = 0;
    for (const [k, [, , len]] of Object.entries(weights.meta.arrays)) { W[k] = wwords; wwords += len; }
    const wt = new Float32Array(wwords);
    // matrices that a workgroup reads with one thread per output channel are stored transposed
    // (input-major), so that neighbouring threads read neighbouring words
    const transposed = new Set(["input_encoder.0.weight", "input_encoder.2.weight", "blocks.0.projection.weight",
      "blocks.0.mlp.0.weight", "blocks.0.mlp.2.weight", "direction_head.0.weight", "scale_head.0.weight"]);
    for (const k of Object.keys(weights.meta.arrays)) {
      const a = weights.arrays[k];
      if (transposed.has(k)) {
        const [rows, cols] = weights.meta.shapes[k];
        const t = new Float32Array(a.length);
        for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) t[c * rows + r] = a[r * cols + c];
        wt.set(t, W[k]);
      } else {
        wt.set(a, W[k]);
      }
    }
    const w = (k) => {
      if (!(k in W)) throw new Error(`missing weight ${k}`);
      return W[k];
    };

    // ---- dynamic regions (vec4 each)
    const NC = meta.colliders.length;
    const nwgV = Math.ceil(N / WG);
    const Dl = {};
    let dwords = 0;
    for (const [k, size] of [["X", N], ["V", N], ["VP", N], ["INERT", N], ["TARGET", N], ["CAND", N], ["GRAD", N], ["LG", N],
      ["LU", N], ["REF", N], ["DISP", N], ["PROP", N], ["DIR", N], ["PULL", N], ["BODY", 2 * N * NC], ["PART", nwgV], ["SCAL", 8]]) {
      Dl[k] = dwords; dwords += size;
    }
    this.D = Dl;
    const H = { H0: 0, N1: 96 * N, HN: 2 * 96 * N, POOL: 3 * 96 * N };
    const hwords = 3 * 96 * N + 96 * nwgV;
    const A = { CG: 0, FRAC: 3 * N, VTCOUNT: 4 * N, EECOUNT: 4 * N + 1, REFRESH: 4 * N + 2, DETECTS: 4 * N + 3, ROUND: 4 * N + 4 };
    A.GF = 4 * N + 16; A.GE = A.GF + TABLE; A.GFC = A.GE + TABLE; A.GEC = A.GFC + TABLE;
    const awords = A.GEC + TABLE;
    this.A = A;
    const Pl = { GFS: 0, GES: TABLE + 1 };
    Pl.GFI = Pl.GES + TABLE + 1; Pl.GEI = Pl.GFI + meta.numFaces; Pl.VT = Pl.GEI + meta.numEdges; Pl.EE = Pl.VT + 2 * capVT;
    const pwords = Pl.EE + 2 * capEE;

    const el = meta.elastic;
    const ph = meta.physics;
    const so = meta.solver;
    const queryRadius = options.queryRadius ?? so.queryRadius;
    const gamma = so.gamma;
    this.queryRadius = queryRadius;
    const layout = {
      u: {
        NV: N, NS: meta.numSurface, NF: meta.numFaces, NE: meta.numEdges, NC, NWG_V: nwgV,
        FREE_COUNT: Math.max(1, 3 * (N - arrays.pinned.reduce((a, b) => a + b, 0))),
        CAP_VT: capVT, CAP_EE: capEE, HISTORY_PASS: 1,
        S_REST: S.rest, S_MASS: S.mass, S_PIN: S.pinned, S_FACES: S.faces, S_EDGES: S.edges, S_HINGES: S.hinges,
        S_BENDW: S.bendW, S_DM: S.dm, S_AREA: S.area, S_TETS: S.tets, S_TETDM: S.tetDm, S_TETVOL: S.tetVol,
        S_INCEPTR: S.incEPtr, S_INCE: S.incE, S_INCHPTR: S.incHPtr, S_INCH: S.incH, S_GRAPHPTR: S.graphPtr,
        S_GRAPH: S.graph, S_NEARPTR: S.nearPtr, S_NEAR: S.near,
        D_X: Dl.X, D_V: Dl.V, D_VP: Dl.VP, D_INERT: Dl.INERT, D_TARGET: Dl.TARGET, D_CAND: Dl.CAND, D_GRAD: Dl.GRAD,
        D_LG: Dl.LG, D_LU: Dl.LU, D_REF: Dl.REF, D_DISP: Dl.DISP, D_PROP: Dl.PROP, D_DIR: Dl.DIR, D_PULL: Dl.PULL,
        D_BODY: Dl.BODY, D_PART: Dl.PART, D_SCAL: Dl.SCAL,
        H_H0: H.H0, H_N1: H.N1, H_HN: H.HN, H_POOL: H.POOL,
        A_CG: A.CG, A_FRAC: A.FRAC, A_VTCOUNT: A.VTCOUNT, A_EECOUNT: A.EECOUNT, A_REFRESH: A.REFRESH,
        A_DETECTS: A.DETECTS, A_ROUND: A.ROUND, A_GF: A.GF, A_GE: A.GE, A_GFC: A.GFC, A_GEC: A.GEC,
        P_GFS: Pl.GFS, P_GES: Pl.GES, P_GFI: Pl.GFI, P_GEI: Pl.GEI, P_VT: Pl.VT, P_EE: Pl.EE,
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
        EDGE_EPS: so.edgeEps, REST_EXCLUSION: so.restExclusion,
        CELL: queryRadius + 1.5 * meta.maxEdge, CG_SCALE: 1048576.0,
      },
      colliders: meta.colliders,
    };
    this.layout = layout;
    this.source = shaderSource(layout) + `\nconst IS_TET = ${meta.kind === "tet"};\n`;
    if (options.patchSource) this.source = options.patchSource(this.source);

    const mk = (size, usage, label) => device.createBuffer({ size: Math.max(16, Math.ceil(size / 16) * 16), usage, label });
    const S_ = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    this.bST = mk(st.byteLength, S_, "static");
    this.bWT = mk(wt.byteLength, S_, "weights");
    this.bD = mk(dwords * 16, S_, "dynamic");
    this.bHB = mk(hwords * 4, S_, "hidden");
    this.bAT = mk(awords * 4, S_, "atomics");
    this.bPL = mk(pwords * 4, S_, "pairs");
    this.bU = mk(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, "params");
    this.bIND = mk(36 * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, "indirect");
    device.queue.writeBuffer(this.bST, 0, st);
    device.queue.writeBuffer(this.bWT, 0, wt);
    this.readBuf = device.createBuffer({ size: N * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.statBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.reading = false;
    this.statReading = false;
    this.capVT = capVT;
    this.capEE = capEE;
    this.pull = null;
  }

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
        { binding: 0, ...storage(true) }, { binding: 1, ...storage(true) }, { binding: 2, ...storage(false) },
        { binding: 3, ...storage(false) }, { binding: 4, ...storage(false) }, { binding: 5, ...storage(false) },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      ],
    });
    const bgl1 = device.createBindGroupLayout({ entries: [{ binding: 0, ...storage(false) }] });
    const layoutA = device.createPipelineLayout({ bindGroupLayouts: [bgl0] });
    const layoutB = device.createPipelineLayout({ bindGroupLayouts: [bgl0, bgl1] });
    this.bg0 = device.createBindGroup({
      layout: bgl0,
      entries: [this.bST, this.bWT, this.bD, this.bHB, this.bAT, this.bPL, this.bU].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    this.bg1 = device.createBindGroup({ layout: bgl1, entries: [{ binding: 0, resource: { buffer: this.bIND } }] });
    const withInd = new Set(["refresh_args", "pair_args", "pred_args"]);
    const names = ["predict", "dat_init", "copy_x_to_cand", "pred_init", "round_clear", "pred_args", "contact_vt", "contact_ee", "vertex_grad", "reduce_rms",
      "nn_encode", "nn_block", "nn_pool", "nn_controller", "propose", "dat_vt", "dat_ee", "dat_apply", "dat_apply_predictor", "finish",
      "refresh_args", "det_clear", "det_count", "det_scan", "det_fill", "det_pairs", "pair_args"];
    this.pipes = {};
    await Promise.all(names.map(async (name) => {
      this.pipes[name] = await device.createComputePipelineAsync({
        layout: withInd.has(name) ? layoutB : layoutA,
        compute: { module, entryPoint: name },
        label: name,
      });
    }));
  }

  /** positions / velocities: Float32Array(N * 3). Resets the optimizer history and the contact snapshot. */
  setState(positions, velocities) {
    const N = this.N;
    const v4 = (src) => {
      const out = new Float32Array(N * 4);
      for (let i = 0; i < N; i++) {
        out[4 * i] = src ? src[3 * i] : 0; out[4 * i + 1] = src ? src[3 * i + 1] : 0; out[4 * i + 2] = src ? src[3 * i + 2] : 0;
      }
      return out;
    };
    const q = this.device.queue;
    const X = v4(positions), V = v4(velocities);
    for (const k of ["X", "CAND", "REF", "PROP", "TARGET", "INERT"]) q.writeBuffer(this.bD, this.D[k] * 16, X);
    q.writeBuffer(this.bD, this.D.V * 16, V);
    q.writeBuffer(this.bD, this.D.VP * 16, V);
    const zero = new Float32Array(N * 4);
    for (const k of ["LG", "LU", "GRAD", "DISP", "DIR", "PULL"]) q.writeBuffer(this.bD, this.D[k] * 16, zero);
    const ls = Math.log(this.meta.network?.initial_scale ?? 1e-4);
    q.writeBuffer(this.bD, this.D.SCAL * 16, new Float32Array([1, 0, 0, 0, ls, ls, ls, 0, 1e-4, 1e-4, 1e-4, 0]));
    // clear the contact accumulators and force a detection at the first step
    q.writeBuffer(this.bAT, 0, new Uint32Array(4 * N + 16));
    q.writeBuffer(this.bAT, this.A.REFRESH * 4, new Uint32Array([1]));
    q.writeBuffer(this.bIND, 0, new Uint32Array(36));
    this.time = 0;
    this.steps = 0;
    this.pull = null;
    this.#writeParams();
  }

  #writeParams() {
    const p = this.pull;
    const velScale = this.dt * Math.exp(-this.damping * this.dt);
    this.device.queue.writeBuffer(this.bU, 0, new Float32Array([
      velScale, this.pullAlpha, p ? 1 : 0, 0,
      p ? p.target[0] : 0, p ? p.target[1] : 0, p ? p.target[2] : 0, 0,
    ]));
  }

  /** Grab: ids with weights in (0, 1], offsets from the target (Float32Array(3 * ids.length)). */
  setPull(ids, weights, offsets, target) {
    const N = this.N;
    const data = new Float32Array(N * 4);
    ids.forEach((id, k) => {
      data[4 * id] = offsets[3 * k]; data[4 * id + 1] = offsets[3 * k + 1]; data[4 * id + 2] = offsets[3 * k + 2];
      data[4 * id + 3] = weights[k];
    });
    this.device.queue.writeBuffer(this.bD, this.D.PULL * 16, data);
    this.pull = { target: [...target] };
    this.#writeParams();
  }

  movePull(target) {
    if (!this.pull) return;
    this.pull.target = [...target];
    this.#writeParams();
  }

  clearPull() {
    if (!this.pull) return;
    this.pull = null;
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

  #detectIfFlagged(pass) {
    // every size comes from refresh_args: zero workgroups when no vertex reached its budget
    pass.setBindGroup(1, this.bg1);
    this.#dispatch(pass, "refresh_args", 1);
    this.#indirect(pass, "det_clear", IND_CLEAR);
    this.#indirect(pass, "det_count", IND_PRIMS);
    this.#indirect(pass, "det_scan", IND_ONE);
    this.#indirect(pass, "det_fill", IND_PRIMS);
    this.#indirect(pass, "det_pairs", IND_QUERY);
    this.#dispatch(pass, "pair_args", 1);
  }

  #encodeStep(pass, finish = true) {
    const N = this.N;
    const nv = Math.ceil(N / WG);
    const tiles = Math.ceil(N / TILE);
    pass.setBindGroup(0, this.bg0);
    pass.setBindGroup(1, this.bg1);
    this.#dispatch(pass, "predict", nv);
    // predictor: move the candidate from x toward the gravity-adjusted inertial target with DAT
    this.#dispatch(pass, "copy_x_to_cand", nv);
    this.#detectIfFlagged(pass);
    this.#dispatch(pass, "dat_init", nv);
    this.#indirect(pass, "dat_vt", IND_VT);
    this.#indirect(pass, "dat_ee", IND_EE);
    this.#dispatch(pass, "dat_apply_predictor", nv);
    for (let k = 1; k < 3; k++) {
      this.#dispatch(pass, "round_clear", 1);
      this.#detectIfFlagged(pass);
      this.#dispatch(pass, "pred_args", 1);
      this.#indirect(pass, "pred_init", IND_PRED);
      this.#indirect(pass, "dat_vt", IND_PRED + 3);
      this.#indirect(pass, "dat_ee", IND_PRED + 6);
      this.#indirect(pass, "dat_apply_predictor", IND_PRED);
    }
    for (let it = 0; it < this.iterations; it++) {
      this.#detectIfFlagged(pass);
      this.#indirect(pass, "contact_vt", IND_VT);
      this.#indirect(pass, "contact_ee", IND_EE);
      this.#dispatch(pass, "vertex_grad", nv);
      this.#dispatch(pass, "reduce_rms", 1);
      this.#dispatch(pass, "nn_encode", tiles);
      this.#dispatch(pass, "nn_block", tiles);
      this.#dispatch(pass, "nn_pool", nv);
      this.#dispatch(pass, "nn_controller", 1);
      this.#dispatch(pass, "propose", nv);
      this.#indirect(pass, "dat_vt", IND_VT);
      this.#indirect(pass, "dat_ee", IND_EE);
      this.#dispatch(pass, "dat_apply", nv);
    }
    this.#detectIfFlagged(pass);
    if (finish) this.#dispatch(pass, "finish", nv);
  }

  /** Encode `count` steps in one command buffer and submit; does not wait. */
  step(count = 1, finish = true) {
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (let s = 0; s < count; s++) this.#encodeStep(pass, finish || s < count - 1);
    pass.end();
    this.device.queue.submit([enc.finish()]);
    this.time += count * this.dt;
    this.steps += count;
  }

  /** Copy the positions to the CPU. Resolves null when a read is already in flight. */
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

  /** Counters for the readout: {vt, ee, detections, rms, scale}. Resolves null while one is in flight. */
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
        vt: Math.min(u[0], this.capVT), ee: Math.min(u[1], this.capEE), vtOverflow: u[0] > this.capVT, eeOverflow: u[1] > this.capEE,
        detections: u[3], rms: f[4], logScale: [f[8], f[9], f[10]], scale: [f[12], f[13], f[14]],
      };
    } finally {
      this.statReading = false;
    }
  }

  /** Debug: read any dynamic region as Float32Array(N * 4). */
  async readRegion(name, count = this.N) {
    const buf = this.device.createBuffer({ size: count * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.bD, this.D[name] * 16, buf, 0, count * 16);
    this.device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(buf.getMappedRange().slice(0));
    buf.destroy();
    return out;
  }

  async readHidden(offsetWords, count) {
    const buf = this.device.createBuffer({ size: count * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.bHB, offsetWords * 4, buf, 0, count * 4);
    this.device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(buf.getMappedRange().slice(0));
    buf.destroy();
    return out;
  }

  destroy() {
    for (const b of [this.bST, this.bWT, this.bD, this.bHB, this.bAT, this.bPL, this.bU, this.bIND, this.readBuf, this.statBuf]) b.destroy();
  }
}
