// Zero-copy native WebGPU renderer for NeDO Playground.
// Shares the same GPUDevice & GPUQueue as NedoGPU so live simulation positions never leave the GPU:
//   sim.bD (D_X) -> compute_face_normals -> gather_vertex_normals -> shadow_pass -> 4x MSAA main_pass -> tether
// Also renders offline playback frames on the exact same canvas with zero flicker.

const RENDER_WGSL = /* wgsl */ `
struct NormParams {
  faceCount: u32,
  rvCount: u32,
  posOffset: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> np: NormParams;
@group(0) @binding(1) var<storage, read> simPos: array<vec4f>;
@group(0) @binding(2) var<storage, read> triIdx: array<u32>;
@group(0) @binding(3) var<storage, read> splitMap: array<u32>;
@group(0) @binding(4) var<storage, read_write> faceNormals: array<vec4f>;

@compute @workgroup_size(64)
fn compute_face_normals(@builtin(global_invocation_id) gid: vec3u) {
  let f = gid.x;
  if (f >= np.faceCount) { return; }
  let a = simPos[np.posOffset + splitMap[triIdx[3u * f]]].xyz;
  let b = simPos[np.posOffset + splitMap[triIdx[3u * f + 1u]]].xyz;
  let c = simPos[np.posOffset + splitMap[triIdx[3u * f + 2u]]].xyz;
  faceNormals[f] = vec4f(cross(b - a, c - a), 0.0);
}
`;

const GATHER_WGSL = /* wgsl */ `
struct NormParams {
  faceCount: u32,
  rvCount: u32,
  posOffset: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> np: NormParams;
@group(0) @binding(1) var<storage, read> simPos: array<vec4f>;
@group(0) @binding(2) var<storage, read> splitMap: array<u32>;
@group(0) @binding(3) var<storage, read> rvFacePtr: array<u32>;
@group(0) @binding(4) var<storage, read> rvFaceIds: array<u32>;
@group(0) @binding(5) var<storage, read> faceNormals: array<vec4f>;
@group(0) @binding(6) var<storage, read> staticAttr: array<vec4f>; // [2*rv]=color+shell, [2*rv+1]=uv+matKind
@group(0) @binding(7) var<storage, read_write> renderVerts: array<vec4f>; // 3 vec4f per rv

@compute @workgroup_size(64)
fn gather_vertex_normals(@builtin(global_invocation_id) gid: vec3u) {
  let rv = gid.x;
  if (rv >= np.rvCount) { return; }
  let p = simPos[np.posOffset + splitMap[rv]].xyz;
  let beg = rvFacePtr[rv];
  let end = rvFacePtr[rv + 1u];
  var n = vec3f(0.0);
  for (var k = beg; k < end; k++) {
    n += faceNormals[rvFaceIds[k]].xyz;
  }
  let l = length(n);
  if (l > 1e-12) { n /= l; } else { n = vec3f(0.0, 1.0, 0.0); }
  let colShell = staticAttr[2u * rv];
  let uvKind = staticAttr[2u * rv + 1u];
  let posOut = p + n * colShell.w;
  renderVerts[3u * rv] = vec4f(posOut, uvKind.x);
  renderVerts[3u * rv + 1u] = vec4f(n, uvKind.y);
  renderVerts[3u * rv + 2u] = vec4f(colShell.xyz, uvKind.z);
}
`;

const SCENE_WGSL = /* wgsl */ `
struct SceneUniforms {
  viewProj: mat4x4f,
  lightViewProj: mat4x4f,
  cameraPos: vec4f,      // xyz = eye, w = isDark
  lightDir: vec4f,       // xyz = normalized toward key light, w = shadowTexel
  stageColor: vec4f,     // rgb = stage disc color, a = shadowOpacity
  grabTarget: vec4f,     // xyz = target world pos, w = active (>0.5)
  grabMeta: vec4u,       // x = posOffset, y = grabVertex, z = isWireDark, w = pad
};

@group(0) @binding(0) var<uniform> u: SceneUniforms;
@group(0) @binding(1) var shadowMap: texture_depth_2d;
@group(0) @binding(2) var shadowSampler: sampler_comparison;

struct VertIn {
  @location(0) posU: vec4f,
  @location(1) normV: vec4f,
  @location(2) colKind: vec4f,
};

struct VertOut {
  @builtin(position) clipPos: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) normal: vec3f,
  @location(2) color: vec3f,
  @location(3) uv: vec2f,
  @location(4) matKind: f32,
  @location(5) shadowCoord: vec3f,
};

@vertex
fn shadow_vs(v: VertIn) -> @builtin(position) vec4f {
  return u.lightViewProj * vec4f(v.posU.xyz, 1.0);
}

@vertex
fn surface_vs(v: VertIn) -> VertOut {
  var o: VertOut;
  let wp = v.posU.xyz;
  o.clipPos = u.viewProj * vec4f(wp, 1.0);
  o.worldPos = wp;
  o.normal = v.normV.xyz;
  o.color = v.colKind.xyz;
  o.uv = vec2f(v.posU.w, v.normV.w);
  o.matKind = v.colKind.w;
  let lp = u.lightViewProj * vec4f(wp, 1.0);
  let ndc = lp.xyz / lp.w;
  o.shadowCoord = vec3f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
  return o;
}

fn sampleShadow(sc: vec3f, bias: f32) -> f32 {
  if (sc.x < 0.01 || sc.x > 0.99 || sc.y < 0.01 || sc.y > 0.99 || sc.z < 0.0 || sc.z > 1.0) {
    return 1.0;
  }
  let t = u.lightDir.w * 1.4;
  let z = sc.z - bias;
  var s = 0.0;
  s += textureSampleCompareLevel(shadowMap, shadowSampler, sc.xy + vec2f(-t, -t), z);
  s += textureSampleCompareLevel(shadowMap, shadowSampler, sc.xy + vec2f(0.0, -t), z);
  s += textureSampleCompareLevel(shadowMap, shadowSampler, sc.xy + vec2f(t, -t), z);
  s += textureSampleCompareLevel(shadowMap, shadowSampler, sc.xy + vec2f(-t, 0.0), z);
  s += textureSampleCompareLevel(shadowMap, shadowSampler, sc.xy, z);
  s += textureSampleCompareLevel(shadowMap, shadowSampler, sc.xy + vec2f(t, 0.0), z);
  s += textureSampleCompareLevel(shadowMap, shadowSampler, sc.xy + vec2f(-t, t), z);
  s += textureSampleCompareLevel(shadowMap, shadowSampler, sc.xy + vec2f(0.0, t), z);
  s += textureSampleCompareLevel(shadowMap, shadowSampler, sc.xy + vec2f(t, t), z);
  return s / 9.0;
}

fn ballColor(uv: vec2f) -> vec3f {
  // Porcelain ball with 4 Google-colored vertical pill stripes
  let u4 = fract(uv.x * 4.0);
  let idx = u32(floor(fract(uv.x) * 4.0)) % 4u;
  let dx = abs(u4 - 0.5);
  let dy = abs(uv.y - 0.5);
  if (dx < 0.042 && dy < 0.28) {
    if (idx == 0u) { return vec3f(0.055, 0.235, 0.905); } // Google Blue (linear)
    if (idx == 1u) { return vec3f(0.823, 0.056, 0.036); } // Google Red
    if (idx == 2u) { return vec3f(0.965, 0.503, 0.002); } // Google Yellow
    return vec3f(0.034, 0.392, 0.086);                    // Google Green
  }
  return vec3f(0.93, 0.94, 0.96);
}

fn neutralToneMap(c: vec3f) -> vec3f {
  // Khronos PBR Neutral tone mapper (matches Three.js NeutralToneMapping!)
  let startCompression = 0.8 - 0.04;
  let desaturation = 0.15;
  let x = min(c.r, min(c.g, c.b));
  let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
  var color = c - vec3f(offset);
  let peak = max(color.r, max(color.g, color.b));
  if (peak < startCompression) { return max(color, vec3f(0.0)); }
  let d = 1.0 - startCompression;
  let newPeak = 1.0 - d * d / (peak + d - startCompression);
  color *= newPeak / peak;
  let g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
  return max(mix(color, vec3f(newPeak), g), vec3f(0.0));
}

fn linearToSrgb(c: vec3f) -> vec3f {
  let lo = c * 12.92;
  let hi = 1.055 * pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.4)) - 0.055;
  return select(hi, lo, c <= vec3f(0.0031308));
}

@fragment
fn surface_fs(in: VertOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  let dpdxP = dpdx(in.worldPos);
  var N = normalize(in.normal);
  if (!front) { N = -N; }
  let V = normalize(u.cameraPos.xyz - in.worldPos);
  let L = u.lightDir.xyz;
  let rimL = normalize(vec3f(-2.2, 1.4, -1.8));
  let isDark = u.cameraPos.w;
  let kind = in.matKind;

  var albedo = in.color;
  if (kind > 1.5 && kind < 2.5) {
    albedo = ballColor(in.uv);
  }

  // Subtle twill weave micro-normal for cloth (kind < 0.5)
  if (kind < 0.5) {
    let wu = in.uv.x * 280.0;
    let wv = in.uv.y * 280.0;
    let tw = sin(wu) * cos(wv) * 0.03;
    let t1 = normalize(dpdxP - N * dot(dpdxP, N) + vec3f(1e-5, 0.0, 0.0));
    let t2 = normalize(cross(N, t1));
    N = normalize(N + (t1 * sin(wu + wv) + t2 * cos(wu - wv)) * 0.016 + N * tw * 0.008);
  }

  let ndl = max(dot(N, L), 0.0);
  let ndv = max(dot(N, V), 0.001);
  let shadow = mix(1.0 - 0.55, 1.0, sampleShadow(in.shadowCoord, 0.0012 + 0.0015 * (1.0 - ndl)));

  // Studio hemisphere + soft room IBL
  let skyCol = mix(vec3f(0.95, 0.97, 1.0), vec3f(0.55, 0.60, 0.72), isDark);
  let gndCol = mix(vec3f(0.72, 0.75, 0.80), vec3f(0.20, 0.22, 0.27), isDark);
  let hemi = mix(gndCol, skyCol, N.y * 0.5 + 0.5) * mix(0.62, 0.48, isDark);

  let H = normalize(L + V);
  let ndh = max(dot(N, H), 0.0);
  let Hrim = normalize(rimL + V);
  let ndhRim = max(dot(N, Hrim), 0.0);
  let fresnel = pow(1.0 - ndv, 4.0);

  var col = vec3f(0.0);
  if (kind < 0.5) {
    // Silk / velvet cloth: soft diffuse + broad specular + bright grazing sheen
    let diff = albedo * (ndl * 1.15 * shadow + hemi + max(dot(N, rimL), 0.0) * 0.35);
    let spec = vec3f(1.0) * (pow(ndh, 28.0) * 0.24 * shadow + pow(ndhRim, 22.0) * 0.14);
    let sheenCol = mix(albedo, vec3f(1.0), 0.35);
    let sheen = sheenCol * fresnel * (0.45 + 0.35 * ndl * shadow);
    col = diff + spec + sheen;
  } else if (kind < 1.5) {
    // Squishy jelly / Google silicone toy: rich wrap diffuse + crisp clearcoat + juicy subsurface glow
    let wrap = max((dot(N, L) + 0.35) / 1.35, 0.0);
    let diff = albedo * (wrap * 1.05 * shadow + hemi * 0.95 + max(dot(N, rimL), 0.0) * 0.38);
    let emissive = albedo * 0.14;
    let coat = vec3f(1.0) * (pow(ndh, 96.0) * 0.85 * shadow + pow(ndh, 18.0) * 0.18 * shadow + pow(ndhRim, 48.0) * 0.32);
    let rimGlow = mix(albedo, vec3f(1.0), 0.45) * fresnel * 0.52;
    col = diff + emissive + coat + rimGlow;
  } else {
    // Porcelain ball & glossy kinematic bodies
    let diff = albedo * (ndl * 1.1 * shadow + hemi + max(dot(N, rimL), 0.0) * 0.32);
    let coat = vec3f(1.0) * (pow(ndh, 110.0) * 0.75 * shadow + pow(ndh, 24.0) * 0.15 * shadow + fresnel * 0.28);
    col = diff + coat;
  }

  let mapped = linearToSrgb(neutralToneMap(col));
  return vec4f(mapped, 1.0);
}

// --- Soft radial stage floor (fades into CSS aurora background, receives PCF shadows) ---
struct GroundOut {
  @builtin(position) clipPos: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) shadowCoord: vec3f,
};

@vertex
fn ground_vs(@builtin(vertex_index) vid: u32) -> GroundOut {
  var pos = array<vec2f, 6>(
    vec2f(-4.5, -4.5), vec2f(4.5, -4.5), vec2f(4.5, 4.5),
    vec2f(-4.5, -4.5), vec2f(4.5, 4.5), vec2f(-4.5, 4.5)
  );
  let p = pos[vid];
  let wp = vec3f(p.x, 0.0, p.y);
  var o: GroundOut;
  o.clipPos = u.viewProj * vec4f(wp, 1.0);
  o.worldPos = wp;
  let lp = u.lightViewProj * vec4f(wp, 1.0);
  let ndc = lp.xyz / lp.w;
  o.shadowCoord = vec3f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
  return o;
}

@fragment
fn ground_fs(in: GroundOut) -> @location(0) vec4f {
  let r = length(in.worldPos.xz) / 4.5;
  if (r >= 1.0) { discard; }
  let s = smoothstep(0.12, 1.0, r);
  let stageAlpha = pow(1.0 - s, 1.6);
  let sh = sampleShadow(in.shadowCoord, 0.0014);
  let shDark = (1.0 - sh) * u.stageColor.a;
  // Blend stage surface with shadow darkening, premultiplied alpha output
  let baseCol = u.stageColor.rgb * (1.0 - shDark * 0.75);
  let a = clamp(stageAlpha * 0.85 + shDark * stageAlpha, 0.0, 1.0);
  let outCol = baseCol * (1.0 - shDark * 0.35);
  return vec4f(outCol * a, a);
}

// --- Wireframe overlay ---
@vertex
fn wire_vs(v: VertIn) -> @builtin(position) vec4f {
  var p = u.viewProj * vec4f(v.posU.xyz, 1.0);
  p.z -= 0.00025 * p.w;
  return p;
}

@fragment
fn wire_fs() -> @location(0) vec4f {
  let c = select(vec3f(0.12, 0.13, 0.15), vec3f(0.91, 0.92, 0.93), u.grabMeta.z != 0u);
  let a = 0.28;
  return vec4f(c * a, a);
}
`;

const TETHER_WGSL = /* wgsl */ `
struct SceneUniforms {
  viewProj: mat4x4f,
  lightViewProj: mat4x4f,
  cameraPos: vec4f,
  lightDir: vec4f,
  stageColor: vec4f,
  grabTarget: vec4f,
  grabMeta: vec4u, // x = posOffset, y = grabVertex
};

@group(0) @binding(0) var<uniform> u: SceneUniforms;
@group(0) @binding(1) var<storage, read> simPos: array<vec4f>;

struct TetherOut {
  @builtin(position) clipPos: vec4f,
  @location(0) color: vec4f,
};

@vertex
fn tether_line_vs(@builtin(vertex_index) vid: u32) -> TetherOut {
  var o: TetherOut;
  let anchor = simPos[u.grabMeta.x + u.grabMeta.y].xyz;
  let pt = select(u.grabTarget.xyz, anchor, vid == 0u);
  o.clipPos = u.viewProj * vec4f(pt, 1.0);
  o.color = vec4f(0.26, 0.52, 0.96, 0.92);
  return o;
}

@fragment
fn tether_fs(in: TetherOut) -> @location(0) vec4f {
  return vec4f(in.color.rgb * in.color.a, in.color.a);
}

// Small 3D billboard dots for anchor (white) and target (Google Blue)
struct DotOut {
  @builtin(position) clipPos: vec4f,
  @location(0) local: vec2f,
  @location(1) color: vec3f,
};

@vertex
fn tether_dot_vs(@builtin(vertex_index) vid: u32) -> DotOut {
  var quad = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0)
  );
  let which = vid / 6u; // 0 = target (blue), 1 = anchor (white)
  let corner = quad[vid % 6u];
  let anchor = simPos[u.grabMeta.x + u.grabMeta.y].xyz;
  let center = select(anchor, u.grabTarget.xyz, which == 0u);
  let clip = u.viewProj * vec4f(center, 1.0);
  let rad = select(0.012, 0.017, which == 0u);
  var o: DotOut;
  let invAspect = bitcast<f32>(u.grabMeta.w);
  o.clipPos = vec4f(clip.xy + corner * rad * vec2f(invAspect, 1.0) * clip.w * 0.85, clip.z, clip.w);
  o.local = corner;
  o.color = select(vec3f(1.0, 1.0, 1.0), vec3f(0.26, 0.52, 0.96), which == 0u);
  return o;
}

@fragment
fn tether_dot_fs(in: DotOut) -> @location(0) vec4f {
  let d = length(in.local);
  if (d > 1.0) { discard; }
  let a = smoothstep(1.0, 0.72, d);
  return vec4f(in.color * a, a);
}
`;

// Minimal column-major 4x4 matrix math (no Three.js needed in WebGPU path)
function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
  }
  return o;
}
function mat4LookAt(eye, target) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let l = Math.hypot(zx, zy, zz) || 1; zx /= l; zy /= l; zz /= l;
  // up = (0, 1, 0)
  let xx = zz, xy = 0, xz = -zx;
  l = Math.hypot(xx, xy, xz) || 1; xx /= l; xz /= l;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
    1,
  ]);
}
function mat4PerspectiveZO(fovY, aspect, near, far, offsetX = 0) {
  const f = 1 / Math.tan(fovY / 2);
  const top = near / f;
  const height = 2 * top;
  const width = aspect * height;
  const left = -width / 2 + offsetX * width;
  const right = left + width;
  const bottom = -top;
  const m = new Float32Array(16);
  m[0] = (2 * near) / (right - left);
  m[5] = (2 * near) / (top - bottom);
  m[8] = (right + left) / (right - left);
  m[9] = (top + bottom) / (top - bottom);
  m[10] = far / (near - far);
  m[11] = -1;
  m[14] = (far * near) / (near - far);
  return m;
}
function mat4OrthoZO(l, r, b, t, n, f) {
  const m = new Float32Array(16);
  m[0] = 2 / (r - l);
  m[5] = 2 / (t - b);
  m[10] = 1 / (n - f);
  m[12] = -(r + l) / (r - l);
  m[13] = -(t + b) / (t - b);
  m[14] = n / (n - f);
  m[15] = 1;
  return m;
}
function hexToLinear(hex) {
  const s = typeof hex === "string" ? parseInt(hex.replace("#", ""), 16) : hex;
  const toLin = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
  return [toLin(((s >> 16) & 255) / 255), toLin(((s >> 8) & 255) / 255), toLin((s & 255) / 255)];
}

export class NedoRenderer {
  static async create(device, canvas) {
    const r = new NedoRenderer(device, canvas);
    await r.#init();
    return r;
  }

  constructor(device, canvas) {
    this.device = device;
    this.canvas = canvas;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context = canvas.getContext("webgpu");
    this.context.configure({ device, format: this.format, alphaMode: "premultiplied" });
    this.msaaTex = null;
    this.depthTex = null;
    this.width = 0;
    this.height = 0;
    this.shadowSize = 1536;
    this.sceneObj = null;
    this.renderedVersion = -1;
    this.dark = false;
    this.showMesh = false;

    const lx = 1.6, ly = 3.2, lz = 1.2;
    const ll = Math.hypot(lx, ly, lz);
    this.lightDir = [lx / ll, ly / ll, lz / ll];
    this.lightViewProj = mat4Mul(
      mat4OrthoZO(-1.6, 1.6, -1.6, 1.6, 0.4, 8.5),
      mat4LookAt([lx, ly, lz], [0, 0.28, 0])
    );
  }

  async #init() {
    const d = this.device;
    this.shadowTex = d.createTexture({
      size: [this.shadowSize, this.shadowSize],
      format: "depth32float",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.shadowView = this.shadowTex.createView();
    this.shadowSampler = d.createSampler({ compare: "less", magFilter: "linear", minFilter: "linear" });

    this.uScene = d.createBuffer({ size: 224, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    const mFace = d.createShaderModule({ code: RENDER_WGSL, label: "face_normals" });
    const mGather = d.createShaderModule({ code: GATHER_WGSL, label: "gather_normals" });
    const mScene = d.createShaderModule({ code: SCENE_WGSL, label: "scene_render" });
    const mTether = d.createShaderModule({ code: TETHER_WGSL, label: "tether_render" });
    for (const [label, mod] of [["face", mFace], ["gather", mGather], ["scene", mScene], ["tether", mTether]]) {
      const ci = await mod.getCompilationInfo?.();
      const errs = ci?.messages?.filter((m) => m.type === "error") ?? [];
      if (errs.length) throw new Error(`${label} WGSL: ` + errs.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("; "));
    }

    this.pFaceNormals = await d.createComputePipelineAsync({ layout: "auto", compute: { module: mFace, entryPoint: "compute_face_normals" } });
    this.pGatherNormals = await d.createComputePipelineAsync({ layout: "auto", compute: { module: mGather, entryPoint: "gather_vertex_normals" } });

    const sceneBGL = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "depth" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "comparison" } },
      ],
    });
    this.bgScene = d.createBindGroup({
      layout: sceneBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uScene } },
        { binding: 1, resource: this.shadowView },
        { binding: 2, resource: this.shadowSampler },
      ],
    });
    const scenePL = d.createPipelineLayout({ bindGroupLayouts: [sceneBGL] });

    const vertexLayout = {
      arrayStride: 48,
      attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x4" },
        { shaderLocation: 1, offset: 16, format: "float32x4" },
        { shaderLocation: 2, offset: 32, format: "float32x4" },
      ],
    };

    const blendPremul = {
      color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
      alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
    };

    const shadowBGL = d.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } }],
    });
    this.bgShadow = d.createBindGroup({
      layout: shadowBGL,
      entries: [{ binding: 0, resource: { buffer: this.uScene } }],
    });
    const shadowPL = d.createPipelineLayout({ bindGroupLayouts: [shadowBGL] });

    this.pShadow = await d.createRenderPipelineAsync({
      layout: shadowPL,
      vertex: { module: mScene, entryPoint: "shadow_vs", buffers: [vertexLayout] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less", depthBias: 2, depthBiasSlopeScale: 2.0 },
    });

    this.pSurface = await d.createRenderPipelineAsync({
      layout: scenePL,
      vertex: { module: mScene, entryPoint: "surface_vs", buffers: [vertexLayout] },
      fragment: { module: mScene, entryPoint: "surface_fs", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: 4 },
    });

    this.pGround = await d.createRenderPipelineAsync({
      layout: scenePL,
      vertex: { module: mScene, entryPoint: "ground_vs" },
      fragment: { module: mScene, entryPoint: "ground_fs", targets: [{ format: this.format, blend: blendPremul }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less" },
      multisample: { count: 4 },
    });

    this.pWire = await d.createRenderPipelineAsync({
      layout: scenePL,
      vertex: { module: mScene, entryPoint: "wire_vs", buffers: [vertexLayout] },
      fragment: { module: mScene, entryPoint: "wire_fs", targets: [{ format: this.format, blend: blendPremul }] },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less" },
      multisample: { count: 4 },
    });

    const tetherBGL = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      ],
    });
    this.tetherBGL = tetherBGL;
    const tetherPL = d.createPipelineLayout({ bindGroupLayouts: [tetherBGL] });

    this.pTetherLine = await d.createRenderPipelineAsync({
      layout: tetherPL,
      vertex: { module: mTether, entryPoint: "tether_line_vs" },
      fragment: { module: mTether, entryPoint: "tether_fs", targets: [{ format: this.format, blend: blendPremul }] },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "always" },
      multisample: { count: 4 },
    });

    this.pTetherDot = await d.createRenderPipelineAsync({
      layout: tetherPL,
      vertex: { module: mTether, entryPoint: "tether_dot_vs" },
      fragment: { module: mTether, entryPoint: "tether_dot_fs", targets: [{ format: this.format, blend: blendPremul }] },
      primitive: { topology: "triangle-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "always" },
      multisample: { count: 4 },
    });

    this.resize(this.canvas.clientWidth || innerWidth, this.canvas.clientHeight || innerHeight);
  }

  resize(cssW, cssH) {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(cssW * dpr));
    const h = Math.max(1, Math.round(cssH * dpr));
    if (w === this.width && h === this.height && this.msaaTex) return;
    this.width = w;
    this.height = h;
    this.canvas.width = w;
    this.canvas.height = h;
    this.msaaTex?.destroy();
    this.depthTex?.destroy();
    this.msaaTex = this.device.createTexture({
      size: [w, h], format: this.format, sampleCount: 4, usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthTex = this.device.createTexture({
      size: [w, h], format: "depth24plus", sampleCount: 4, usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.msaaView = this.msaaTex.createView();
    this.depthView = this.depthTex.createView();
  }

  /**
   * Build GPU geometry buffers for a scene.
   * Accepts the same scene.json metadata + initial surface positions + kinematic bodies.
   */
  setScene(meta, initPos, bodiesData) {
    this.clearScene();
    const d = this.device;
    const nv = meta.mesh.numVerts;
    const idx = meta.mesh.indices;
    const nf = idx.length / 3;

    // Split vertices for extruded solids so 90-degree edges stay crisp (same rule as original page)
    let splitMap, ridx, rn;
    if (meta.kind === "tet" && !meta.mesh.smoothNormals) {
      const seen = new Map(), map = [];
      ridx = new Uint32Array(idx.length);
      for (let f = 0; f < nf; f++) {
        const i0 = idx[3 * f] * 3, i1 = idx[3 * f + 1] * 3, i2 = idx[3 * f + 2] * 3;
        const ax = initPos[i1] - initPos[i0], ay = initPos[i1 + 1] - initPos[i0 + 1], az = initPos[i1 + 2] - initPos[i0 + 2];
        const bx = initPos[i2] - initPos[i0], by = initPos[i2 + 1] - initPos[i0 + 1], bz = initPos[i2 + 2] - initPos[i0 + 2];
        const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
        const l = Math.hypot(nx, ny, nz) || 1;
        const nzz = nz / l;
        const cls = nzz > 0.72 ? 1 : nzz < -0.72 ? 2 : 0;
        for (let k = 0; k < 3; k++) {
          const v = idx[3 * f + k], key = v * 3 + cls;
          let r = seen.get(key);
          if (r === undefined) { r = map.length; seen.set(key, r); map.push(v); }
          ridx[3 * f + k] = r;
        }
      }
      splitMap = Uint32Array.from(map);
      rn = map.length;
    } else {
      splitMap = Uint32Array.from({ length: nv }, (_, i) => i);
      ridx = Uint32Array.from(idx);
      rn = nv;
    }

    // Per-sim-vertex linear RGB color + cloth layer shell offset
    const vCol = new Float32Array(nv * 3);
    const vShell = new Float32Array(nv);
    const multiCloth = meta.kind === "cloth" && meta.mesh.colorRuns.length > 1;
    let at = 0, layer = 0;
    for (const [hex, count] of meta.mesh.colorRuns) {
      const [r, g, b] = hexToLinear(hex);
      for (let i = 0; i < count && at < nv; i++, at++) {
        vCol[3 * at] = r; vCol[3 * at + 1] = g; vCol[3 * at + 2] = b;
        vShell[at] = multiCloth ? layer * 0.0012 : 0;
      }
      layer++;
    }

    // Build staticAttr: [2*rv] = (r, g, b, shell), [2*rv+1] = (u, v, matKind, 0)
    const matKind = meta.kind === "cloth" ? 0 : 1;
    const staticAttr = new Float32Array(rn * 8);
    for (let rv = 0; rv < rn; rv++) {
      const sv = splitMap[rv];
      const x = initPos[3 * sv], y = initPos[3 * sv + 1], z = initPos[3 * sv + 2];
      staticAttr[8 * rv] = vCol[3 * sv];
      staticAttr[8 * rv + 1] = vCol[3 * sv + 1];
      staticAttr[8 * rv + 2] = vCol[3 * sv + 2];
      staticAttr[8 * rv + 3] = vShell[sv];
      staticAttr[8 * rv + 4] = meta.kind === "cloth" ? x * 2.2 : x * 4 + z * 4;
      staticAttr[8 * rv + 5] = meta.kind === "cloth" ? z * 2.2 : y * 4;
      staticAttr[8 * rv + 6] = matKind;
      staticAttr[8 * rv + 7] = 0;
    }

    // Build incident face CSR per render vertex for GPU vertex normal gather
    const inc = Array.from({ length: rn }, () => []);
    const edgeSet = new Set();
    const edgeList = [];
    for (let f = 0; f < nf; f++) {
      const a = ridx[3 * f], b = ridx[3 * f + 1], c = ridx[3 * f + 2];
      inc[a].push(f); inc[b].push(f); inc[c].push(f);
      for (const [u, v] of [[a, b], [b, c], [c, a]]) {
        const lo = u < v ? u : v, hi = u < v ? v : u;
        const key = lo * 131072 + hi;
        if (!edgeSet.has(key)) { edgeSet.add(key); edgeList.push(lo, hi); }
      }
    }
    const rvFacePtr = new Uint32Array(rn + 1);
    for (let i = 0; i < rn; i++) rvFacePtr[i + 1] = rvFacePtr[i] + inc[i].length;
    const rvFaceIds = new Uint32Array(rvFacePtr[rn]);
    for (let i = 0, o = 0; i < rn; i++) for (const f of inc[i]) rvFaceIds[o++] = f;
    const wireIdx = Uint32Array.from(edgeList);

    const mk = (arr, usage) => {
      const b = d.createBuffer({ size: Math.max(16, Math.ceil(arr.byteLength / 16) * 16), usage: usage | GPUBufferUsage.COPY_DST });
      d.queue.writeBuffer(b, 0, arr);
      return b;
    };

    const S = GPUBufferUsage.STORAGE;
    const bTriIdx = mk(ridx, S | GPUBufferUsage.INDEX);
    const bWireIdx = mk(wireIdx, GPUBufferUsage.INDEX);
    const bSplit = mk(splitMap, S);
    const bRvFacePtr = mk(rvFacePtr, S);
    const bRvFaceIds = mk(rvFaceIds, S);
    const bStaticAttr = mk(staticAttr, S);
    const bFaceNormals = d.createBuffer({ size: Math.max(16, nf * 16), usage: S });
    const bRenderVerts = d.createBuffer({ size: Math.max(48, rn * 48), usage: S | GPUBufferUsage.VERTEX });
    const bPlaybackPos = d.createBuffer({ size: Math.max(16, nv * 16), usage: S | GPUBufferUsage.COPY_DST });
    const bNormParams = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    // Kinematic bodies (each packed into 48B/vert interleaved vertex buffer)
    const bodies = bodiesData.map((bd) => {
      const vb = d.createBuffer({ size: Math.max(48, bd.vertData.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      d.queue.writeBuffer(vb, 0, bd.vertData);
      const ib = mk(bd.indices, GPUBufferUsage.INDEX);
      return { name: bd.name, static: bd.static, offset: bd.offset, meta: bd.meta, vb, ib, indexCount: bd.indices.length, vertData: bd.vertData, rawIdx: bd.indices, uvb: bd.uvb, colorLin: bd.colorLin, matKind: bd.matKind };
    });

    this.sceneObj = {
      nv, rn, nf, indexCount: ridx.length, wireCount: wireIdx.length,
      bTriIdx, bWireIdx, bSplit, bRvFacePtr, bRvFaceIds, bStaticAttr,
      bFaceNormals, bRenderVerts, bPlaybackPos, bNormParams,
      bodies,
      posBuf: bPlaybackPos,
      posOffset: 0,
      bgFace: null, bgGather: null, bgTether: null,
      playbackV4: new Float32Array(nv * 4),
    };
    this.#bindPosBuffer(bPlaybackPos, 0);
    this.uploadPlaybackPositions(initPos);
  }

  #bindPosBuffer(posBuf, posOffset) {
    const s = this.sceneObj;
    if (!s) return;
    const d = this.device;
    s.posBuf = posBuf;
    s.posOffset = posOffset;
    d.queue.writeBuffer(s.bNormParams, 0, new Uint32Array([s.nf, s.rn, posOffset, 0]));
    s.bgFace = d.createBindGroup({
      layout: this.pFaceNormals.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: s.bNormParams } },
        { binding: 1, resource: { buffer: posBuf } },
        { binding: 2, resource: { buffer: s.bTriIdx } },
        { binding: 3, resource: { buffer: s.bSplit } },
        { binding: 4, resource: { buffer: s.bFaceNormals } },
      ],
    });
    s.bgGather = d.createBindGroup({
      layout: this.pGatherNormals.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: s.bNormParams } },
        { binding: 1, resource: { buffer: posBuf } },
        { binding: 2, resource: { buffer: s.bSplit } },
        { binding: 3, resource: { buffer: s.bRvFacePtr } },
        { binding: 4, resource: { buffer: s.bRvFaceIds } },
        { binding: 5, resource: { buffer: s.bFaceNormals } },
        { binding: 6, resource: { buffer: s.bStaticAttr } },
        { binding: 7, resource: { buffer: s.bRenderVerts } },
      ],
    });
    s.bgTether = d.createBindGroup({
      layout: this.tetherBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uScene } },
        { binding: 1, resource: { buffer: posBuf } },
      ],
    });
    this.renderedVersion = -1;
  }

  /** Zero-copy binding: attach NedoGPU's live position buffer directly to the renderer! */
  attachLiveSim(sim) {
    if (!this.sceneObj) return;
    if (sim) this.#bindPosBuffer(sim.bD, sim.D.X);
    else this.#bindPosBuffer(this.sceneObj.bPlaybackPos, 0);
  }

  /** Upload CPU positions (for offline playback or XPBD fallback). */
  uploadPlaybackPositions(xyz) {
    const s = this.sceneObj;
    if (!s) return;
    if (s.posBuf !== s.bPlaybackPos) this.#bindPosBuffer(s.bPlaybackPos, 0);
    const out = s.playbackV4;
    const nv = s.nv;
    for (let i = 0; i < nv; i++) {
      out[4 * i] = xyz[3 * i];
      out[4 * i + 1] = xyz[3 * i + 1];
      out[4 * i + 2] = xyz[3 * i + 2];
    }
    this.device.queue.writeBuffer(s.bPlaybackPos, 0, out);
    this.renderedVersion = -1;
  }

  /** Update a moving kinematic body (e.g. spinning ball during offline playback). */
  updateBody(bodyIdx, xyz) {
    const b = this.sceneObj?.bodies[bodyIdx];
    if (!b) return;
    const nv = b.meta.numVerts;
    const nrm = new Float32Array(nv * 3);
    const idx = b.rawIdx;
    for (let f = 0; f < idx.length; f += 3) {
      const ia = idx[f] * 3, ib = idx[f + 1] * 3, ic = idx[f + 2] * 3;
      const ax = xyz[ib] - xyz[ia], ay = xyz[ib + 1] - xyz[ia + 1], az = xyz[ib + 2] - xyz[ia + 2];
      const bx = xyz[ic] - xyz[ia], by = xyz[ic + 1] - xyz[ia + 1], bz = xyz[ic + 2] - xyz[ia + 2];
      const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
      nrm[ia] += nx; nrm[ia + 1] += ny; nrm[ia + 2] += nz;
      nrm[ib] += nx; nrm[ib + 1] += ny; nrm[ib + 2] += nz;
      nrm[ic] += nx; nrm[ic + 1] += ny; nrm[ic + 2] += nz;
    }
    const vd = b.vertData;
    const [cr, cg, cb] = b.colorLin;
    for (let i = 0; i < nv; i++) {
      const l = Math.hypot(nrm[3 * i], nrm[3 * i + 1], nrm[3 * i + 2]) || 1;
      const o = 12 * i;
      vd[o] = xyz[3 * i]; vd[o + 1] = xyz[3 * i + 1]; vd[o + 2] = xyz[3 * i + 2]; vd[o + 3] = b.uvb[2 * i];
      vd[o + 4] = nrm[3 * i] / l; vd[o + 5] = nrm[3 * i + 1] / l; vd[o + 6] = nrm[3 * i + 2] / l; vd[o + 7] = b.uvb[2 * i + 1];
      vd[o + 8] = cr; vd[o + 9] = cg; vd[o + 10] = cb; vd[o + 11] = b.matKind;
    }
    this.device.queue.writeBuffer(b.vb, 0, vd);
    this.renderedVersion = -1;
  }

  render(cam, opts = {}) {
    const s = this.sceneObj;
    if (!s || !this.msaaView) return;
    const d = this.device;

    const aspect = this.width / Math.max(1, this.height);
    const proj = mat4PerspectiveZO(cam.fovY, aspect, 0.02, 60, cam.offsetX || 0);
    const view = mat4LookAt(cam.eye, cam.target);
    const viewProj = mat4Mul(proj, view);

    const uData = new ArrayBuffer(224);
    const f32 = new Float32Array(uData);
    const u32 = new Uint32Array(uData);
    f32.set(viewProj, 0);
    f32.set(this.lightViewProj, 16);
    f32.set([cam.eye[0], cam.eye[1], cam.eye[2], this.dark ? 1 : 0], 32);
    f32.set([this.lightDir[0], this.lightDir[1], this.lightDir[2], 1 / this.shadowSize], 36);
    const sc = this.dark ? [0.16, 0.17, 0.19, 0.45] : [0.98, 0.99, 1.0, 0.24];
    f32.set(sc, 40);
    const grab = opts.grab;
    const grabOn = !!(grab && grab.active && grab.vertex !== 0xffffffff);
    f32.set([grabOn ? grab.target[0] : 0, grabOn ? grab.target[1] : 0, grabOn ? grab.target[2] : 0, grabOn ? 1 : 0], 44);
    u32[48] = s.posOffset;
    u32[49] = grabOn ? grab.vertex : 0;
    u32[50] = this.dark ? 1 : 0;
    f32[51] = 1 / Math.max(0.1, aspect);
    d.queue.writeBuffer(this.uScene, 0, uData);

    const enc = d.createCommandEncoder();
    const version = opts.positionVersion ?? -2;
    if (version !== this.renderedVersion || version < 0) {
      const cpass = enc.beginComputePass();
      cpass.setPipeline(this.pFaceNormals);
      cpass.setBindGroup(0, s.bgFace);
      cpass.dispatchWorkgroups(Math.ceil(s.nf / 64));
      cpass.setPipeline(this.pGatherNormals);
      cpass.setBindGroup(0, s.bgGather);
      cpass.dispatchWorkgroups(Math.ceil(s.rn / 64));
      cpass.end();

      const spass = enc.beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: { view: this.shadowView, depthClearValue: 1.0, depthLoadOp: "clear", depthStoreOp: "store" },
      });
      spass.setPipeline(this.pShadow);
      spass.setBindGroup(0, this.bgShadow);
      spass.setVertexBuffer(0, s.bRenderVerts);
      spass.setIndexBuffer(s.bTriIdx, "uint32");
      spass.drawIndexed(s.indexCount);
      for (const b of s.bodies) {
        spass.setVertexBuffer(0, b.vb);
        spass.setIndexBuffer(b.ib, "uint32");
        spass.drawIndexed(b.indexCount);
      }
      spass.end();
      this.renderedVersion = version;
    }

    const viewTex = this.context.getCurrentTexture().createView();
    const rpass = enc.beginRenderPass({
      colorAttachments: [{
        view: this.msaaView,
        resolveTarget: viewTex,
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
        loadOp: "clear",
        storeOp: "discard",
      }],
      depthStencilAttachment: { view: this.depthView, depthClearValue: 1.0, depthLoadOp: "clear", depthStoreOp: "discard" },
    });

    // 1. Soft radial stage floor
    rpass.setPipeline(this.pGround);
    rpass.setBindGroup(0, this.bgScene);
    rpass.draw(6);

    // 2. Deformable NeDO mesh + kinematic bodies
    rpass.setPipeline(this.pSurface);
    rpass.setBindGroup(0, this.bgScene);
    rpass.setVertexBuffer(0, s.bRenderVerts);
    rpass.setIndexBuffer(s.bTriIdx, "uint32");
    rpass.drawIndexed(s.indexCount);
    for (const b of s.bodies) {
      rpass.setVertexBuffer(0, b.vb);
      rpass.setIndexBuffer(b.ib, "uint32");
      rpass.drawIndexed(b.indexCount);
    }

    // 3. Optional wireframe overlay
    if (this.showMesh && s.wireCount > 0) {
      rpass.setPipeline(this.pWire);
      rpass.setBindGroup(0, this.bgScene);
      rpass.setVertexBuffer(0, s.bRenderVerts);
      rpass.setIndexBuffer(s.bWireIdx, "uint32");
      rpass.drawIndexed(s.wireCount);
    }

    // 4. Live GPU pull tether + markers (reads anchor vertex directly from GPU buffer!)
    if (grabOn) {
      rpass.setPipeline(this.pTetherLine);
      rpass.setBindGroup(0, s.bgTether);
      rpass.draw(2);
      rpass.setPipeline(this.pTetherDot);
      rpass.setBindGroup(0, s.bgTether);
      rpass.draw(12);
    }

    rpass.end();
    d.queue.submit([enc.finish()]);
  }

  clearScene() {
    const s = this.sceneObj;
    if (!s) return;
    for (const b of [s.bTriIdx, s.bWireIdx, s.bSplit, s.bRvFacePtr, s.bRvFaceIds, s.bStaticAttr, s.bFaceNormals, s.bRenderVerts, s.bPlaybackPos, s.bNormParams]) b.destroy();
    for (const b of s.bodies) { b.vb.destroy(); b.ib.destroy(); }
    this.sceneObj = null;
  }

  destroy() {
    this.clearScene();
    this.msaaTex?.destroy();
    this.depthTex?.destroy();
    this.shadowTex?.destroy();
    this.uScene?.destroy();
  }
}

/** Build static interleaved vertex buffer data (48B/vert) for a kinematic body mesh. */
export function buildBodyBufferData(b, positions) {
  const nv = b.numVerts;
  const isBall = b.name === "ball";
  const colorLin = hexToLinear(b.color);
  const matKind = isBall ? 2 : 3;

  // Spherical UVs around body centroid (for porcelain ball stripes)
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < nv; i++) { cx += positions[3 * i]; cy += positions[3 * i + 1]; cz += positions[3 * i + 2]; }
  cx /= nv; cy /= nv; cz /= nv;
  const uvb = new Float32Array(nv * 2);
  for (let i = 0; i < nv; i++) {
    const dx = positions[3 * i] - cx, dy = positions[3 * i + 1] - cy, dz = positions[3 * i + 2] - cz;
    const r = Math.hypot(dx, dy, dz) || 1;
    uvb[2 * i] = 0.5 + Math.atan2(dz, dx) / (2 * Math.PI);
    uvb[2 * i + 1] = 0.5 + Math.asin(Math.max(-1, Math.min(1, dy / r))) / Math.PI;
  }

  let vertData, indices;
  if (isBall) {
    indices = Uint32Array.from(b.indices);
    const nrm = new Float32Array(nv * 3);
    for (let f = 0; f < indices.length; f += 3) {
      const ia = indices[f] * 3, ib = indices[f + 1] * 3, ic = indices[f + 2] * 3;
      const ax = positions[ib] - positions[ia], ay = positions[ib + 1] - positions[ia + 1], az = positions[ib + 2] - positions[ia + 2];
      const bx = positions[ic] - positions[ia], by = positions[ic + 1] - positions[ia + 1], bz = positions[ic + 2] - positions[ia + 2];
      const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
      nrm[ia] += nx; nrm[ia + 1] += ny; nrm[ia + 2] += nz;
      nrm[ib] += nx; nrm[ib + 1] += ny; nrm[ib + 2] += nz;
      nrm[ic] += nx; nrm[ic + 1] += ny; nrm[ic + 2] += nz;
    }
    vertData = new Float32Array(nv * 12);
    for (let i = 0; i < nv; i++) {
      const l = Math.hypot(nrm[3 * i], nrm[3 * i + 1], nrm[3 * i + 2]) || 1;
      const o = 12 * i;
      vertData[o] = positions[3 * i]; vertData[o + 1] = positions[3 * i + 1]; vertData[o + 2] = positions[3 * i + 2]; vertData[o + 3] = uvb[2 * i];
      vertData[o + 4] = nrm[3 * i] / l; vertData[o + 5] = nrm[3 * i + 1] / l; vertData[o + 6] = nrm[3 * i + 2] / l; vertData[o + 7] = uvb[2 * i + 1];
      vertData[o + 8] = colorLin[0]; vertData[o + 9] = colorLin[1]; vertData[o + 10] = colorLin[2]; vertData[o + 11] = matKind;
    }
  } else {
    // Non-indexed flat normals for crisp architectural stands & extruded Google G
    const nf = b.indices.length / 3;
    vertData = new Float32Array(nf * 3 * 12);
    indices = new Uint32Array(nf * 3);
    for (let f = 0; f < nf; f++) {
      const i0 = b.indices[3 * f], i1 = b.indices[3 * f + 1], i2 = b.indices[3 * f + 2];
      const p0 = [positions[3 * i0], positions[3 * i0 + 1], positions[3 * i0 + 2]];
      const p1 = [positions[3 * i1], positions[3 * i1 + 1], positions[3 * i1 + 2]];
      const p2 = [positions[3 * i2], positions[3 * i2 + 1], positions[3 * i2 + 2]];
      const ax = p1[0] - p0[0], ay = p1[1] - p0[1], az = p1[2] - p0[2];
      const bx = p2[0] - p0[0], by = p2[1] - p0[1], bz = p2[2] - p0[2];
      let nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
      const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
      const pts = [p0, p1, p2];
      for (let k = 0; k < 3; k++) {
        const vi = 3 * f + k;
        indices[vi] = vi;
        const o = 12 * vi;
        vertData[o] = pts[k][0]; vertData[o + 1] = pts[k][1]; vertData[o + 2] = pts[k][2]; vertData[o + 3] = 0;
        vertData[o + 4] = nx; vertData[o + 5] = ny; vertData[o + 6] = nz; vertData[o + 7] = 0;
        vertData[o + 8] = colorLin[0]; vertData[o + 9] = colorLin[1]; vertData[o + 10] = colorLin[2]; vertData[o + 11] = matKind;
      }
    }
  }
  return { name: b.name, static: !!b.static, offset: b.static ? -1 : b._offset, meta: b, vertData, indices, uvb, colorLin, matKind };
}
