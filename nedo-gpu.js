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
  const TILE = L.tile, TQ = TILE / 4, VG = TILE / 8, NT = 24 * VG;
  const U8 = (f) => [0, 1, 2, 3, 4, 5, 6, 7].map(f).join("\n  ");
  // acc[0..7] += W^T src over 96 inputs (weights input-major with row stride ldw, columns off + c0 .. + 3)
  const MM = (src, W, ldw, off, acc) => `for (var j = 0u; j < 96u; j++) {
    let w = wv(${W} + j * ${ldw}u + ${off} + c0);
    let va = ${src}[j * ${TQ}u + vq]; let vb = ${src}[j * ${TQ}u + vq + 1u];
    ${acc}[0] += w * va.x; ${acc}[1] += w * va.y; ${acc}[2] += w * va.z; ${acc}[3] += w * va.w;
    ${acc}[4] += w * vb.x; ${acc}[5] += w * vb.y; ${acc}[6] += w * vb.z; ${acc}[7] += w * vb.w;
  }`;
  // the thread's 4 channels x 8 vertices into shared memory, channel-major
  const STORE_T = (dst, a) => `for (var k = 0u; k < 4u; k++) {
    ${dst}[(c0 + k) * ${TQ}u + vq] = vec4f(${a}[0][k], ${a}[1][k], ${a}[2][k], ${a}[3][k]);
    ${dst}[(c0 + k) * ${TQ}u + vq + 1u] = vec4f(${a}[4][k], ${a}[5][k], ${a}[6][k], ${a}[7][k]);
  }`;
  // layer norm over the 96 channels of each vertex (two passes, as torch), in place on a[0..7]
  const LN = (a, G, B) => `
  ${U8((i) => `NP[cg * ${TILE}u + 8u * vg + ${i}u] = dot(${a}[${i}], vec4f(1.0));`)}
  workgroupBarrier();
  if (lid < ${TILE}u) { var s = 0.0; for (var c = 0u; c < 24u; c++) { s += NP[c * ${TILE}u + lid]; } NQ[lid].x = s / 96.0; }
  workgroupBarrier();
  ${U8((i) => `{ let d = ${a}[${i}] - vec4f(NQ[8u * vg + ${i}u].x); NP[cg * ${TILE}u + 8u * vg + ${i}u] = dot(d, d); }`)}
  workgroupBarrier();
  if (lid < ${TILE}u) { var s = 0.0; for (var c = 0u; c < 24u; c++) { s += NP[c * ${TILE}u + lid]; } NQ[lid].y = inverseSqrt(s / 96.0 + 1e-5); }
  workgroupBarrier();
  { let g = wv(${G} + c0); let b = wv(${B} + c0);
  ${U8((i) => `{ let q = NQ[8u * vg + ${i}u]; ${a}[${i}] = (${a}[${i}] - vec4f(q.x)) * q.y * g + b; }`)} }`;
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
  pull_step: f32,  // farthest the pull target moves toward the pointer in one step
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
  if (i == 0u && P.pull_on > 0.5) {
    // the pull target chases the pointer (P.pull_target) at a bounded speed, in simulated time
    let t = D[D_SCAL + 4u].xyz;
    let d = P.pull_target.xyz - t;
    let len = length(d);
    if (len > 0.0) { D[D_SCAL + 4u] = vec4f(t + d * min(1.0, P.pull_step / len), 0.0); }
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
  D[D_PROP + i] = vec4f(tgt, 0.0);
  D[D_DISP + i] = vec4f(tgt - x, 0.0);
  atomicStore(&AT[A_FRAC + i], bitcast<u32>(1.0));
  for (var s = 0u; s < NC; s++) {
    let hit = body_query(x, s);
    D[D_BODY + 2u * (i * NC + s)] = vec4f(hit.p, 0.0);
    D[D_BODY + 2u * (i * NC + s) + 1u] = vec4f(hit.n, 0.0);
  }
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
fn pred_args() {
  let on = atomicExchange(&AT[A_ROUND], 0u) != 0u;
  IND[24u] = select(0u, (NV + ${WG - 1}u) / ${WG}u, on); IND[25u] = 1u; IND[26u] = 1u;
  IND[27u] = select(0u, IND[12u], on); IND[28u] = 1u; IND[29u] = 1u;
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

fn contact_vt(k: u32) {
  vt_pair_force(PL[P_VT + 2u * k], PL[P_VT + 2u * k + 1u], CLOTH_RADIUS, CLOTH_K, CLOTH_FRICTION);
}

fn contact_ee(k: u32) {
  ee_pair_force(PL[P_EE + 2u * k], PL[P_EE + 2u * k + 1u], CLOTH_RADIUS, CLOTH_K, CLOTH_FRICTION);
}

var<workgroup> red: array<f32, ${WG}>;

// vertex-triangle pairs first, then edge-edge pairs, in one dispatch
@compute @workgroup_size(${WG})
fn contact_pairs(@builtin(global_invocation_id) gid: vec3u) {
  let nvt = min(atomicLoad(&AT[A_VTCOUNT]), CAP_VT);
  let nee = min(atomicLoad(&AT[A_EECOUNT]), CAP_EE);
  if (gid.x < nvt) { contact_vt(gid.x); } else if (gid.x - nvt < nee) { contact_ee(gid.x - nvt); }
}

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
      g += pw.w * P.pull_alpha * m / (DT * DT) * (x - (D[D_SCAL + 4u].xyz + pw.xyz));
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


// ------------------------------------------------------------------------------ network
// A workgroup takes TILE vertices. Thread (cg, vg) owns channels 4cg..4cg+3 of vertices 8vg..8vg+7, so each
// weight it loads feeds 32 multiply-adds. Layer inputs sit in shared memory channel-major as vec4s of 4 vertices.
var<workgroup> NA: array<vec4f, ${96 * TQ}>;
var<workgroup> NB: array<vec4f, ${96 * TQ}>;
var<workgroup> NP: array<f32, ${24 * TILE}>;
var<workgroup> NQ: array<vec2f, ${TILE}>;

fn wv(i: u32) -> vec4f { return vec4f(WT[i], WT[i + 1u], WT[i + 2u], WT[i + 3u]); }
fn hv(i: u32) -> vec4f { return vec4f(HB[i], HB[i + 1u], HB[i + 2u], HB[i + 3u]); }
fn hstore(i: u32, x: vec4f) { HB[i] = x.x; HB[i + 1u] = x.y; HB[i + 2u] = x.z; HB[i + 3u] = x.w; }
fn silu4(x: vec4f) -> vec4f { return vec4f(silu(x.x), silu(x.y), silu(x.z), silu(x.w)); }
fn gelu4(x: vec4f) -> vec4f { return vec4f(gelu(x.x), gelu(x.y), gelu(x.z), gelu(x.w)); }
@compute @workgroup_size(${NT})
fn nn_encode(@builtin(local_invocation_id) lid3: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let lid = lid3.x; let cg = lid % 24u; let vg = lid / 24u; let c0 = 4u * cg; let vq = 2u * vg;
  let base = wid.x * ${TILE}u;
  // rms of the free gradient from vertex_grad's partial sums (every workgroup reduces them the same way)
  // (64 strided sums and a tree, the same order as a single 64-thread reduction)
  for (var r = lid; r < 64u; r += ${NT}u) {
    var s = 0.0;
    for (var k = r; k < NWG_V; k += 64u) { s += D[D_PART + k].x; }
    NP[r] = s;
  }
  workgroupBarrier();
  for (var h = 32u; h > 0u; h >>= 1u) {
    for (var r = lid; r < h; r += ${NT}u) { NP[r] += NP[r + h]; }
    workgroupBarrier();
  }
  if (lid == 0u) { NQ[0].x = max(sqrt(NP[0] / f32(FREE_COUNT)), 1e-30); }
  workgroupBarrier();
  let rms = NQ[0].x;
  if (wid.x == 0u && lid == 0u) { var sc = D[D_SCAL]; sc.x = rms; D[D_SCAL] = sc; }
  workgroupBarrier();
  // features: soft_clip(g / rms), soft_clip(last_g / rms), soft_clip(last_update / exp(log_scale))
  let ls = D[D_SCAL + 1u].xyz;
  for (var e = lid; e < ${TILE * 9}u; e += ${NT}u) {
    let t = e / 9u; let k = e % 9u; let v = base + t;
    var f = 0.0;
    if (v < NV) {
      let comp = k % 3u;
      if (k < 3u) { f = soft_clip(D[D_GRAD + v][comp] / rms); }
      else if (!pinned(v)) {
        if (k < 6u) { f = soft_clip(D[D_LG + v][comp] / rms); }
        else { f = soft_clip(D[D_LU + v][comp] / max(exp(ls[comp]), 1e-37)); }
      }
    }
    NP[k * ${TILE}u + t] = f;
  }
  workgroupBarrier();
  var acc: array<vec4f, 8>;
  // hidden = silu(W0 f + b0)
  { let b = wv(W_ENC0B + c0); ${U8((i) => `acc[${i}] = b;`)} }
  for (var k = 0u; k < 9u; k++) {
    let w = wv(W_ENC0W + k * 96u + c0);
    let o = k * ${TILE}u + 8u * vg;
    ${U8((i) => `acc[${i}] += w * NP[o + ${i}u];`)}
  }
  ${U8((i) => `acc[${i}] = silu4(acc[${i}]);`)}
  ${STORE_T("NA", "acc")}
  workgroupBarrier();
  // h0 = W2 hidden + b2
  { let b = wv(W_ENC2B + c0); ${U8((i) => `acc[${i}] = b;`)} }
  ${MM("NA", "W_ENC2W", 96, "0u", "acc")}
  ${U8((i) => `if (base + 8u * vg + ${i}u < NV) { hstore(H_H0 + (base + 8u * vg + ${i}u) * 96u + c0, acc[${i}]); }`)}
  ${LN("acc", "W_N1W", "W_N1B")}
  ${U8((i) => `if (base + 8u * vg + ${i}u < NV) { hstore(H_N1 + (base + 8u * vg + ${i}u) * 96u + c0, acc[${i}]); }`)}
}

@compute @workgroup_size(${NT})
fn nn_block(@builtin(local_invocation_id) lid3: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let lid = lid3.x; let cg = lid % 24u; let vg = lid / 24u; let c0 = 4u * cg; let vq = 2u * vg;
  let base = wid.x * ${TILE}u;
  var acc: array<vec4f, 8>;
  var xr: array<vec4f, 8>;
  // 1. neighbour mean of norm1(h0) (self loop included)
  ${U8((i) => `{
    let v = base + 8u * vg + ${i}u;
    var m = vec4f(0.0);
    if (v < NV) {
      let a = ST[S_GRAPHPTR + v]; let e = ST[S_GRAPHPTR + v + 1u];
      for (var k = a; k < e; k++) { m += hv(H_N1 + ST[S_GRAPH + k] * 96u + c0); }
      m /= f32(max(e - a, 1u));
    }
    acc[${i}] = m;
  }`)}
  ${STORE_T("NA", "acc")}
  workgroupBarrier();
  // 2. x = h0 + projection(mean)
  { let b = wv(W_PROJB + c0); ${U8((i) => `xr[${i}] = b + hv(H_H0 + min(base + 8u * vg + ${i}u, NV - 1u) * 96u + c0);`)} }
  ${MM("NA", "W_PROJW", 96, "0u", "xr")}
  // 3. y = norm2(x)
  ${U8((i) => `acc[${i}] = xr[${i}];`)}
  ${LN("acc", "W_N2W", "W_N2B")}
  ${STORE_T("NB", "acc")}
  workgroupBarrier();
  // 4. x += W_m2 gelu(W_m0 y + b_m0) + b_m2, over four chunks of 96 hidden channels
  { let b = wv(W_M2B + c0); ${U8((i) => `xr[${i}] += b;`)} }
  for (var q = 0u; q < 4u; q++) {
    { let b = wv(W_M0B + q * 96u + c0); ${U8((i) => `acc[${i}] = b;`)} }
    ${MM("NB", "W_M0W", 384, "q * 96u", "acc")}
    ${U8((i) => `acc[${i}] = gelu4(acc[${i}]);`)}
    ${STORE_T("NA", "acc")}
    workgroupBarrier();
    ${MM("NA", "(W_M2W + q * 9216u)", 96, "0u", "xr")}
    workgroupBarrier();
  }
  // 5. hn = output_norm(x); per-workgroup sums of hn feed the scale controller
  ${U8((i) => `acc[${i}] = xr[${i}];`)}
  ${LN("acc", "W_ONW", "W_ONB")}
  {
    var ps = vec4f(0.0);
    ${U8((i) => `if (base + 8u * vg + ${i}u < NV) { ps += acc[${i}]; }`)}
    NP[vg * 96u + c0] = ps.x; NP[vg * 96u + c0 + 1u] = ps.y; NP[vg * 96u + c0 + 2u] = ps.z; NP[vg * 96u + c0 + 3u] = ps.w;
  }
  ${STORE_T("NB", "acc")}
  workgroupBarrier();
  for (var c = lid; c < 96u; c += ${NT}u) {
    var s = 0.0;
    for (var g = 0u; g < ${VG}u; g++) { s += NP[g * 96u + c]; }
    HB[H_POOL + wid.x * 96u + c] = s;
  }
  // 6. direction = tanh(W_d2 silu(W_d0 hn + b) + b)
  { let b = wv(W_D0B + c0); ${U8((i) => `acc[${i}] = b;`)} }
  ${MM("NB", "W_D0W", 96, "0u", "acc")}
  ${U8((i) => `acc[${i}] = silu4(acc[${i}]);`)}
  ${STORE_T("NA", "acc")}
  workgroupBarrier();
  for (var e = lid; e < ${TILE * 3}u; e += ${NT}u) {
    let t = e / 3u; let k = e % 3u;
    var d = WT[W_D2B + k];
    for (var j = 0u; j < 96u; j++) { d += WT[W_D2W + k * 96u + j] * NA[j * ${TQ}u + t / 4u][t % 4u]; }
    NP[t * 3u + k] = safe_tanh(d);
  }
  workgroupBarrier();
  if (lid < ${TILE}u) {
    let v = base + lid;
    if (v < NV) { D[D_DIR + v] = vec4f(NP[lid * 3u], NP[lid * 3u + 1u], NP[lid * 3u + 2u], 0.0); }
  }
}

var<workgroup> pooled: array<f32, 96>;
var<workgroup> sh1: array<f32, 96>;
var<workgroup> next_ls: array<f32, 3>;

// The scale controller on the mean hidden state, evaluated identically by every workgroup, then the proposal.
@compute @workgroup_size(${WG})
fn propose(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid3: vec3u,
           @builtin(workgroup_id) wid: vec3u) {
  let lid = lid3.x;
  for (var c = lid; c < 96u; c += ${WG}u) {
    var s = 0.0;
    for (var w = 0u; w < NTILES; w++) { s += HB[H_POOL + w * 96u + c]; }
    pooled[c] = s / f32(NV);
  }
  workgroupBarrier();
  for (var c = lid; c < 96u; c += ${WG}u) {
    var a = WT[W_S0B + c];
    for (var j = 0u; j < 96u; j++) { a += WT[W_S0W + j * 96u + c] * pooled[j]; }
    sh1[c] = silu(a);
  }
  workgroupBarrier();
  if (lid < 3u) {
    var o = WT[W_S2B + lid];
    for (var j = 0u; j < 96u; j++) { o += WT[W_S2W + lid * 96u + j] * sh1[j]; }
    let controller = 2.0 * safe_tanh(o / 2.0) - 1.0;
    next_ls[lid] = max(D[D_SCAL + 1u][lid] + controller, MIN_LOG_SCALE);
  }
  workgroupBarrier();
  let next = vec3f(next_ls[0], next_ls[1], next_ls[2]);
  let scale = exp(next);
  if (gid.x == 0u) {
    D[D_SCAL + 2u] = vec4f(scale, 0.0);                          // step size of this update
    D[D_SCAL + 3u] = vec4f(min(next, vec3f(MAX_LOG_SCALE)), 0.0); // history (DAT-capped), committed by dat_apply
  }
  let i = gid.x;
  if (i >= NV) { return; }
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

fn dat_vt(k: u32) {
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

fn dat_ee(k: u32) {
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
@compute @workgroup_size(${WG})
fn dat_pairs(@builtin(global_invocation_id) gid: vec3u) {
  let nvt = min(atomicLoad(&AT[A_VTCOUNT]), CAP_VT);
  let nee = min(atomicLoad(&AT[A_EECOUNT]), CAP_EE);
  if (gid.x < nvt) { dat_vt(gid.x); } else if (gid.x - nvt < nee) { dat_ee(gid.x - nvt); }
}

// history = (raw gradient, applied update); flags a snapshot refresh when a vertex reaches the budget
@compute @workgroup_size(${WG})
fn dat_apply(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i == 0u) { D[D_SCAL + 1u] = D[D_SCAL + 3u]; } // the log-scale history, now that propose is done with it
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
  if (i == 0u) { atomicStore(&AT[A_ROUND], 0u); } // a later round re-projects only after a refresh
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
  var n = array<u32, 4>(0u, max(max(NF, NE), NV), NS + NE, 1u);
  for (var k = 0u; k < 4u; k++) {
    var wgs = (n[k] + ${WG - 1}u) / ${WG}u;
    if (!on) { wgs = 0u; }
    IND[3u * k] = wgs; IND[3u * k + 1u] = 1u; IND[3u * k + 2u] = 1u;
  }
}


@compute @workgroup_size(${WG})
fn det_count(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  // (the hash counts were zeroed by the previous scan)
  if (k < NV) { D[D_REF + k] = D[D_CAND + k]; } // the new snapshot reference
  if (k == 0u) {
    atomicStore(&AT[A_VTCOUNT], 0u); atomicStore(&AT[A_EECOUNT], 0u);
    atomicStore(&AT[A_REFRESH], 0u); atomicAdd(&AT[A_DETECTS], 1u); atomicStore(&AT[A_ROUND], 1u);
  }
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
      run += atomicExchange(&AT[src + cell], 0u); // zero the count for the next detection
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
  IND[12u] = (nvt + nee + ${WG - 1}u) / ${WG}u; IND[13u] = 1u; IND[14u] = 1u;
}
`;
}

// indirect argument slots (in u32 words)
const IND_PRIMS = 3, IND_QUERY = 6, IND_ONE = 9, IND_PAIRS = 12, IND_PRED = 24;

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
    // vertices per network workgroup: 32 needs ~28 KB of shared memory, 16 fits the 16 KB default
    const tile = device.limits.maxComputeWorkgroupStorageSize >= 28 * 1024 && N > 1024 ? 32 : 16;
    this.tile = tile;
    const ntiles = Math.ceil(N / tile);
    const hwords = 3 * 96 * N + 96 * ntiles;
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
      tile,
      u: {
        NV: N, NS: meta.numSurface, NF: meta.numFaces, NE: meta.numEdges, NC, NWG_V: nwgV, NTILES: ntiles,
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
    // positions ride along with step batches into a small ring of staging buffers
    this.ring = [0, 1, 2].map(() => ({ buf: device.createBuffer({ size: N * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), busy: false }));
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
    const names = ["predict", "pred_init", "pred_args", "contact_pairs", "vertex_grad",
      "nn_encode", "nn_block", "propose", "dat_pairs", "dat_apply", "dat_apply_predictor", "finish",
      "refresh_args", "det_count", "det_scan", "det_fill", "det_pairs", "pair_args"];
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
      velScale, this.pullAlpha, p ? 1 : 0, p ? p.speed * this.dt : 0,
      p ? p.goal[0] : 0, p ? p.goal[1] : 0, p ? p.goal[2] : 0, 0,
    ]));
  }

  /**
   * Grab: ids with weights in (0, 1], offsets from the target (Float32Array(3 * ids.length)). The target starts at
   * `target` and follows movePull's goal at up to `speed` m/s of simulated time.
   */
  setPull(ids, weights, offsets, target, speed = 1e9) {
    const N = this.N;
    const data = new Float32Array(N * 4);
    ids.forEach((id, k) => {
      data[4 * id] = offsets[3 * k]; data[4 * id + 1] = offsets[3 * k + 1]; data[4 * id + 2] = offsets[3 * k + 2];
      data[4 * id + 3] = weights[k];
    });
    this.device.queue.writeBuffer(this.bD, this.D.PULL * 16, data);
    this.device.queue.writeBuffer(this.bD, (this.D.SCAL + 4) * 16, new Float32Array([target[0], target[1], target[2], 0]));
    this.pull = { goal: [...target], speed };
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
    this.device.queue.writeBuffer(this.bD, this.D.PULL * 16, new Float32Array(this.N * 4));
    this.#writeParams();
  }

  setDamping(rate) {
    this.damping = rate;
    this.#writeParams();
  }

  // ---------------------------------------------------------------------------------- stepping
  #dispatch(pass, name, count) {
    if (this.recording) { this.recording.push([name, count, false]); return; }
    pass.setPipeline(this.pipes[name]);
    pass.dispatchWorkgroups(count);
  }

  #indirect(pass, name, slot) {
    if (this.recording) { this.recording.push([name, slot, true]); return; }
    pass.setPipeline(this.pipes[name]);
    pass.dispatchWorkgroupsIndirect(this.bIND, slot * 4);
  }

  #detectIfFlagged(pass) {
    // every size comes from refresh_args: zero workgroups when no vertex reached its budget
    pass.setBindGroup(1, this.bg1);
    this.#dispatch(pass, "refresh_args", 1);
    this.#indirect(pass, "det_count", IND_PRIMS);
    this.#indirect(pass, "det_scan", IND_ONE);
    this.#indirect(pass, "det_fill", IND_PRIMS);
    this.#indirect(pass, "det_pairs", IND_QUERY);
    this.#dispatch(pass, "pair_args", 1);
  }

  #encodeStep(pass, finish = true) {
    const N = this.N;
    const nv = Math.ceil(N / WG);
    const tiles = Math.ceil(N / this.tile);
    pass.setBindGroup(0, this.bg0);
    pass.setBindGroup(1, this.bg1);
    // predictor: move the candidate from x toward the gravity-adjusted inertial target with DAT
    this.#dispatch(pass, "predict", nv);
    this.#detectIfFlagged(pass);
    this.#indirect(pass, "dat_pairs", IND_PAIRS);
    this.#dispatch(pass, "dat_apply_predictor", nv);
    for (let k = 1; k < 3; k++) { // repeated only after a contact refresh
      this.#detectIfFlagged(pass);
      this.#dispatch(pass, "pred_args", 1);
      this.#indirect(pass, "pred_init", IND_PRED);
      this.#indirect(pass, "dat_pairs", IND_PRED + 3);
      this.#indirect(pass, "dat_apply_predictor", IND_PRED);
    }
    for (let it = 0; it < this.iterations; it++) {
      this.#detectIfFlagged(pass);
      this.#indirect(pass, "contact_pairs", IND_PAIRS);
      this.#dispatch(pass, "vertex_grad", nv);
      this.#dispatch(pass, "nn_encode", tiles);
      this.#dispatch(pass, "nn_block", tiles);
      this.#dispatch(pass, "propose", nv);
      this.#indirect(pass, "dat_pairs", IND_PAIRS);
      this.#dispatch(pass, "dat_apply", nv);
    }
    this.#detectIfFlagged(pass);
    if (finish) this.#dispatch(pass, "finish", nv);
  }

  /**
   * Encode `count` steps in one command buffer and submit; does not wait. With `onPositions`, the positions after
   * the batch are copied out in the same submit and handed over as (Float32Array xyz, step count) once the GPU is
   * done with it (skipped when every staging buffer is still mapped).
   */
  step(count = 1, finish = true, onPositions = null) {
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (let s = 0; s < count; s++) this.#encodeStep(pass, finish || s < count - 1);
    pass.end();
    const slot = onPositions ? this.ring.find((r) => !r.busy) : null;
    if (slot) {
      slot.busy = true;
      enc.copyBufferToBuffer(this.bD, this.D.X * 16, slot.buf, 0, this.N * 16);
    }
    this.device.queue.submit([enc.finish()]);
    this.time += count * this.dt;
    this.steps += count;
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
  }

  /** Run `count` steps one kernel per submit and return {kernel: [calls, ms]} (diagnostics only: slow). */
  async profile(count = 1) {
    const calls = this.recording = [];
    const dummy = { setBindGroup() {} };
    try { for (let s = 0; s < count; s++) this.#encodeStep(dummy); } finally { this.recording = null; }
    const out = {};
    await this.device.queue.onSubmittedWorkDone();
    for (const [name, arg, ind] of calls) {
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setBindGroup(0, this.bg0);
      pass.setBindGroup(1, this.bg1);
      if (ind) this.#indirect(pass, name, arg); else this.#dispatch(pass, name, arg);
      pass.end();
      const t0 = performance.now();
      this.device.queue.submit([enc.finish()]);
      await this.device.queue.onSubmittedWorkDone();
      const o = out[name] ??= [0, 0];
      o[0]++; o[1] += performance.now() - t0;
    }
    this.time += count * this.dt;
    this.steps += count;
    return out;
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
    for (const b of [this.bST, this.bWT, this.bD, this.bHB, this.bAT, this.bPL, this.bU, this.bIND, this.readBuf, this.statBuf, ...this.ring.map((r) => r.buf)]) b.destroy();
  }
}
