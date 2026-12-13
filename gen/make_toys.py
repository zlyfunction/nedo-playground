"""Generate the 'google_toys' squishy elastic toy scene for NeDO Playground.

Creates four recognizable Google-themed 3D volumetric tetrahedral squishy toys:
  0. Stan (T-Rex / Chrome Dino)  — Google Green  (#34A853)
  1. Antigravity (A-chevron)     — Google Blue   (#4285F4)
  2. Gemini (4-point sparkle)    — Gemini Violet (#8E75FF)
  3. Nano Banana                 — Google Yellow (#FBBC05)

Writes:
  ../data/google_toys/nedo.bin.gz   native NeDO WebGPU model pack
  ../data/google_toys/scene.json    mesh metadata, colors, groups, camera
  ../data/google_toys/sim.json      XPBD fallback geometry & parameters
"""

import gzip
import json
import math
import os
import struct
from collections import defaultdict

import numpy as np
from scipy.spatial import Delaunay

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "data", "google_toys")
os.makedirs(OUT_DIR, exist_ok=True)


# --------------------------------------------------------------------------- 2D polygon utilities
def point_in_poly(pts, poly):
    """Vectorized ray-casting point-in-polygon for Nx2 pts and Mx2 CCW/CW poly."""
    x, y = pts[:, 0], pts[:, 1]
    px, py = poly[:, 0], poly[:, 1]
    px2, py2 = np.roll(px, -1), np.roll(py, -1)
    inside = np.zeros(len(pts), dtype=bool)
    for i in range(len(poly)):
        cond = (py[i] > y) != (py2[i] > y)
        x_int = px[i] + (y - py[i]) * (px2[i] - px[i]) / (py2[i] - py[i] + 1e-30)
        inside ^= cond & (x < x_int)
    return inside


def dist_to_poly_edges(pts, poly):
    """Minimum Euclidean distance from each Nx2 point to polygon boundary segments."""
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    ab2 = np.sum(ab * ab, axis=1) + 1e-30
    dmin = np.full(len(pts), np.inf)
    for i in range(len(poly)):
        ap = pts - a[i]
        t = np.clip((ap @ ab[i]) / ab2[i], 0.0, 1.0)
        proj = a[i] + t[:, None] * ab[i]
        d = np.linalg.norm(pts - proj, axis=1)
        dmin = np.minimum(dmin, d)
    return dmin


def resample_poly(poly, spacing):
    """Resample closed 2D polygon at approximately uniform spacing."""
    poly = np.asarray(poly, dtype=np.float64)
    closed = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    total = seg.sum()
    n = max(16, int(round(total / spacing)))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, total, n, endpoint=False)
    x = np.interp(t, s, closed[:, 0])
    y = np.interp(t, s, closed[:, 1])
    pts = np.stack([x, y], axis=1)
    # Ensure CCW orientation
    area = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    if area < 0:
        pts = pts[::-1]
    return pts


def chaikin_smooth(poly, iters=2, closed=True):
    """Corner-cutting Chaikin smoothing for clean organic silhouettes."""
    p = np.asarray(poly, dtype=np.float64)
    for _ in range(iters):
        p_next = np.roll(p, -1, axis=0)
        q = 0.75 * p + 0.25 * p_next
        r = 0.25 * p + 0.75 * p_next
        out = np.empty((len(p) * 2, 2), dtype=np.float64)
        out[0::2] = q
        out[1::2] = r
        p = out
    return p


def triangulate_polygon(poly, spacing):
    """Create a quality 2D triangulation of a simple 2D polygon using filtered Delaunay + smoothing."""
    bnd = resample_poly(poly, spacing)
    nb = len(bnd)

    # Hexagonal interior point grid
    lo, hi = bnd.min(0), bnd.max(0)
    dy = spacing * math.sqrt(3) / 2
    ys = np.arange(lo[1] + dy * 0.5, hi[1], dy)
    xs = np.arange(lo[0] + spacing * 0.5, hi[0], spacing)
    grid = []
    for row, y in enumerate(ys):
        shift = 0.5 * spacing if (row % 2 == 1) else 0.0
        for x in xs:
            grid.append([x + shift, y])
    grid = np.array(grid, dtype=np.float64) if grid else np.zeros((0, 2))
    if len(grid):
        inside = point_in_poly(grid, bnd)
        grid = grid[inside]
        if len(grid):
            d = dist_to_poly_edges(grid, bnd)
            grid = grid[d >= spacing * 0.52]

    pts = np.vstack([bnd, grid]) if len(grid) else bnd.copy()
    tri = Delaunay(pts).simplices

    # Keep triangles whose centroid and edge midpoints lie inside the polygon
    p0, p1, p2 = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    cent = (p0 + p1 + p2) / 3.0
    m01 = 0.5 * (p0 + p1)
    m12 = 0.5 * (p1 + p2)
    m20 = 0.5 * (p2 + p0)
    # Check small offset from boundary for midpoints so boundary edges pass
    keep = point_in_poly(cent, bnd)
    # Also reject exterior chord triangles whose midpoint is strictly outside
    for mid in (m01, m12, m20):
        outside = ~point_in_poly(mid, bnd)
        far = dist_to_poly_edges(mid, bnd) > spacing * 0.15
        keep &= ~(outside & far)
    tri = tri[keep]

    # Drop any unused vertices and remap
    used = np.unique(tri.ravel())
    remap = np.full(len(pts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    pts = pts[used]
    tri = remap[tri]

    # Identify boundary vertices (edges with count == 1)
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    uniq, cnt = np.unique(edges, axis=0, return_counts=True)
    bnd_verts = set(uniq[cnt == 1].ravel().tolist())

    # Laplacian smoothing on interior 2D vertices for near-equilateral triangles
    nbrs = defaultdict(set)
    for a, b, c in tri:
        nbrs[a].update((b, c))
        nbrs[b].update((a, c))
        nbrs[c].update((a, b))
    for _ in range(6):
        new_pts = pts.copy()
        for v in range(len(pts)):
            if v in bnd_verts or not nbrs[v]:
                continue
            new_pts[v] = pts[list(nbrs[v])].mean(axis=0)
        pts = new_pts

    # Ensure positive 2D orientation
    e1 = pts[tri[:, 1]] - pts[tri[:, 0]]
    e2 = pts[tri[:, 2]] - pts[tri[:, 0]]
    cross2d = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    flip = cross2d < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return pts, tri, bnd


def extrude_pillowed_tets(v2, t2, bnd, depth, layers=3, pillow=0.38):
    """Extrude 2D triangulation into a pillowed/beveled 3D conforming tet mesh."""
    n = len(v2)
    d_bnd = dist_to_poly_edges(v2, bnd)
    d_max = max(float(d_bnd.max()), 1e-6)
    # Smooth pillow factor in [1 - pillow, 1.0]: strictly positive everywhere (no slivers!)
    z_scale = (1.0 - pillow) + pillow * np.sqrt(np.clip(d_bnd / d_max, 0.0, 1.0))

    zs = np.linspace(-depth / 2.0, depth / 2.0, layers + 1)
    verts = np.concatenate([
        np.column_stack([v2, z * z_scale]) for z in zs
    ], axis=0)

    # Conforming 3-tet prism split with index-ordered diagonals
    tets = []
    tri = np.sort(t2, axis=1)
    a, b, c = tri.T
    for k in range(layers):
        lo, hi = k * n, (k + 1) * n
        A, B, C = a + lo, b + lo, c + lo
        A2, B2, C2 = a + hi, b + hi, c + hi
        tets += [
            np.stack([A, B, C, C2], 1),
            np.stack([A, B, B2, C2], 1),
            np.stack([A, A2, B2, C2], 1),
        ]
    tets = np.concatenate(tets, axis=0)
    # Fix orientation so det([v1-v0, v2-v0, v3-v0]) > 0
    e = verts[tets[:, 1:]] - verts[tets[:, :1]]
    det = np.linalg.det(e)
    flip = det < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    e = verts[tets[:, 1:]] - verts[tets[:, :1]]
    assert np.all(np.linalg.det(e) > 1e-11), f"Degenerate tet! min det = {np.linalg.det(e).min()}"
    # Center horizontally & vertically
    centre = (verts.min(0) + verts.max(0)) / 2.0
    return verts - centre, tets


# --------------------------------------------------------------------------- 4 Google Toy Silhouettes
def poly_stan_dino(height=0.28):
    """Stan the Google T-Rex / Chrome Dino silhouette (facing right, chunky squishy toy)."""
    # Hand-crafted iconic T-Rex silhouette in unit coordinates [0..1]
    raw = [
        # Tail tip (left) sweeping up to back
        (0.00, 0.34), (0.04, 0.48), (0.12, 0.42), (0.24, 0.44),
        # Back & neck rising to big T-Rex head
        (0.38, 0.56), (0.48, 0.72), (0.50, 0.94), (0.56, 1.00),
        # Top of snout
        (0.92, 1.00), (0.98, 0.94), (0.98, 0.78),
        # Open mouth notch & lower jaw
        (0.74, 0.78), (0.74, 0.72), (0.88, 0.72), (0.88, 0.65),
        # Throat & tiny adorable T-Rex arm
        (0.68, 0.65), (0.68, 0.56), (0.82, 0.56), (0.82, 0.47),
        (0.75, 0.47), (0.75, 0.50), (0.66, 0.50),
        # Round belly down to front leg
        (0.64, 0.36), (0.56, 0.24), (0.56, 0.04), (0.63, 0.04),
        (0.63, 0.00), (0.47, 0.00), (0.47, 0.18),
        # Gap between legs
        (0.38, 0.18), (0.38, 0.04), (0.44, 0.04), (0.44, 0.00),
        (0.28, 0.00), (0.28, 0.20),
        # Under-tail sweep back to tip
        (0.16, 0.24), (0.05, 0.28),
    ]
    pts = np.array(raw, dtype=np.float64)
    pts = chaikin_smooth(pts, iters=1)
    pts *= height
    return pts


def poly_antigravity(height=0.27):
    """Google Antigravity iconic sleek upward floating A-chevron / levitation arch."""
    # Bold sculpted A-wing arch (outer chevron + smooth vaulted underside)
    raw = [
        # Left foot (bottom-left)
        (-0.46, 0.00), (-0.42, 0.16), (-0.18, 0.84),
        # Rounded apex
        (-0.08, 1.00), (0.08, 1.00),
        # Right leg going down
        (0.18, 0.84), (0.42, 0.16), (0.46, 0.00),
        # Right foot bottom & inner arch curving up
        (0.26, 0.00), (0.16, 0.28), (0.06, 0.46),
        (0.00, 0.50), (-0.06, 0.46), (-0.16, 0.28),
        # Left foot bottom
        (-0.26, 0.00),
    ]
    pts = np.array(raw, dtype=np.float64)
    pts = chaikin_smooth(pts, iters=2)
    pts *= height
    return pts


def poly_gemini(height=0.29):
    """Iconic 4-pointed concave curved Gemini sparkle star (plump, no needle tips)."""
    n = 128
    theta = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    # Superellipse |x|^p + |y|^p = 1 with p = 0.58 -> authentic concave Gemini sparkle
    p = 0.58
    c, s = np.cos(theta), np.sin(theta)
    r = (np.abs(c) ** p + np.abs(s) ** p) ** (-1.0 / p)
    # Gently round the 4 tips so triangles at tips stay well-conditioned
    r = np.minimum(r, 0.93)
    pts = np.stack([r * c, r * s], axis=1)
    pts = chaikin_smooth(pts, iters=1)
    pts *= height * 0.55
    return pts


def poly_nano_banana(height=0.29):
    """Adorable plump curved Google Nano Banana toy with cute stem."""
    n = 36
    t = np.linspace(0.0, 1.0, n)
    ang = np.linspace(-2.32, -0.28, n)
    R = 0.54
    cx = R * np.cos(ang)
    cy = R * np.sin(ang)
    nx = np.cos(ang)
    ny = np.sin(ang)
    # Plump banana body, smoothly rounded bottom tip, slender curved neck + stubby stem at top
    body = 0.148 * np.sin(math.pi * np.clip(t, 0.0, 1.0)) ** 0.52 + 0.026
    neck = 1.0 - 0.50 * np.exp(-((t - 0.92) / 0.10) ** 2)
    stem_tip = 0.015 * np.exp(-((t - 1.0) / 0.05) ** 2)
    w = body * neck + stem_tip
    outer = np.stack([cx + w * nx, cy + w * ny], axis=1)
    inner = np.stack([cx - w * nx, cy - w * ny], axis=1)[::-1]
    pts = np.vstack([outer, inner])
    pts = chaikin_smooth(pts, iters=1)
    span = max(pts[:, 0].max() - pts[:, 0].min(), pts[:, 1].max() - pts[:, 1].min())
    pts = (pts - pts.mean(0)) * (height / span)
    return pts


# --------------------------------------------------------------------------- Mesh assembly & packing
def extract_surface(verts, tets):
    """Extract outward-oriented boundary triangles and reorder vertices so surface verts come first."""
    # Each tet (a, b, c, d) with det > 0 has 4 outward-facing triangles:
    # (a, c, b), (a, b, d), (b, c, d), (a, d, c)
    f0 = tets[:, [0, 2, 1]]
    f1 = tets[:, [0, 1, 3]]
    f2 = tets[:, [1, 2, 3]]
    f3 = tets[:, [0, 3, 2]]
    all_f = np.concatenate([f0, f1, f2, f3], axis=0)
    keys = np.sort(all_f, axis=1)
    # Count occurrences of each sorted triple
    _, idx, counts = np.unique(keys, axis=0, return_index=True, return_counts=True)
    bnd_faces = all_f[idx[counts == 1]]

    # Reorder vertices: surface vertices [0..ns-1], interior vertices [ns..n-1]
    n = len(verts)
    surf_ids = np.unique(bnd_faces.ravel())
    is_surf = np.zeros(n, dtype=bool)
    is_surf[surf_ids] = True
    int_ids = np.nonzero(~is_surf)[0]
    order = np.concatenate([surf_ids, int_ids])
    inv = np.empty(n, dtype=np.int64)
    inv[order] = np.arange(n)

    new_verts = verts[order]
    new_tets = inv[tets]
    new_faces = inv[bnd_faces]
    return new_verts, new_tets, new_faces, len(surf_ids)


def rot_mat(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def csr(lists, n):
    ptr = np.zeros(n + 1, np.uint32)
    ptr[1:] = np.cumsum([len(x) for x in lists])
    flat = np.fromiter((v for x in lists for v in x), np.uint32, count=int(ptr[-1]))
    return ptr, flat


def pack_nedo(meta, arrays, path):
    index, blobs, offset = {}, [], 0
    for key, arr in arrays.items():
        arr = np.ascontiguousarray(arr)
        dtype = {np.dtype(np.float32): "f32", np.dtype(np.uint32): "u32"}[arr.dtype]
        index[key] = [dtype, offset, int(arr.size)]
        blobs.append(arr.tobytes())
        offset += arr.nbytes
    meta = dict(meta, arrays=index)
    head = json.dumps(meta, separators=(",", ":")).encode()
    head += b" " * (-(len(head) + 4) % 4)
    with gzip.open(path, "wb") as fh:
        fh.write(struct.pack("<I", len(head)))
        fh.write(head)
        for b in blobs:
            fh.write(b)
    return os.path.getsize(path)


def build_google_toys():
    specs = [
        ("stan", "Stan", "#34A853", poly_stan_dino(0.28), 0.019, 0.112, 0.26, [-0.42, 0.16, 0.03], (4, 10, -4)),
        ("antigravity", "Antigravity", "#4285F4", poly_antigravity(0.27), 0.019, 0.112, 0.26, [-0.14, 0.28, -0.03], (-4, -8, 5)),
        ("gemini", "Gemini", "#8E75FF", poly_gemini(0.28), 0.018, 0.115, 0.28, [0.14, 0.40, 0.03], (5, 10, -6)),
        ("nanobanana", "Nano Banana", "#FBBC05", poly_nano_banana(0.28), 0.018, 0.112, 0.30, [0.42, 0.52, -0.02], (-4, -10, 8)),
    ]

    surf_verts_list, int_verts_list = [], []
    surf_comps_list, int_comps_list = [], []
    color_runs = []
    groups = []
    # Collect per-toy local meshes first, then pack all surface verts before all interior verts
    toy_meshes = []
    for comp_id, (key, label, color, poly, spacing, depth, pillow, pos, rot_deg) in enumerate(specs):
        v2, t2, bnd = triangulate_polygon(poly, spacing)
        v3, tets = extrude_pillowed_tets(v2, t2, bnd, depth, layers=3, pillow=pillow)
        R = rot_mat(0, rot_deg[0]) @ rot_mat(2, rot_deg[2]) @ rot_mat(1, rot_deg[1])
        v3 = v3 @ R.T
        v3[:, 0] += pos[0]
        v3[:, 1] += pos[1] - v3[:, 1].min()
        v3[:, 2] += pos[2]
        v3, tets, faces, ns = extract_surface(v3, tets)
        toy_meshes.append((comp_id, key, label, color, v3, tets, faces, ns))
        print(f"  {label:12s}: {len(v3):4d} verts ({ns:4d} surf), {len(tets):4d} tets, {len(faces):4d} faces")

    # Combine with ALL surface vertices first [0..total_surf-1], then ALL interior vertices [total_surf..N-1]
    total_surf = sum(m[7] for m in toy_meshes)
    surf_off = 0
    int_off = total_surf
    all_tets, all_faces = [], []

    for comp_id, key, label, color, v3, tets, faces, ns in toy_meshes:
        ni = len(v3) - ns
        surf_verts_list.append(v3[:ns])
        int_verts_list.append(v3[ns:])
        surf_comps_list.append(np.full(ns, comp_id, dtype=np.int64))
        int_comps_list.append(np.full(ni, comp_id, dtype=np.int64))
        color_runs.append([color, ns])
        groups.append({"name": key, "label": label, "color": color, "comp": comp_id})

        # Remap local vertex index -> global vertex index
        l2g = np.empty(len(v3), dtype=np.int64)
        l2g[:ns] = np.arange(ns) + surf_off
        l2g[ns:] = np.arange(ni) + int_off
        all_tets.append(l2g[tets])
        all_faces.append(l2g[faces])
        surf_off += ns
        int_off += ni

    rest = np.concatenate(surf_verts_list + int_verts_list, axis=0).astype(np.float32)
    comp = np.concatenate(surf_comps_list + int_comps_list, axis=0).astype(np.int64)
    tets = np.concatenate(all_tets, axis=0).astype(np.int64)
    faces = np.concatenate(all_faces, axis=0).astype(np.int64)
    n = len(rest)
    assert int(faces.max()) < total_surf

    # Unique surface edges
    e_raw = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    edges = np.unique(np.sort(e_raw, axis=1), axis=0).astype(np.int64)

    # All tet edges for GNN message-passing graph
    te_raw = np.concatenate([
        tets[:, [0, 1]], tets[:, [0, 2]], tets[:, [0, 3]],
        tets[:, [1, 2]], tets[:, [1, 3]], tets[:, [2, 3]],
    ], axis=0)
    graph_edges = np.unique(np.sort(te_raw, axis=1), axis=0).astype(np.int64)

    # Material: bouncy squishy Google silicone/jelly (aligned with official NeDO volumetric ball: E=8.5e4, nu=0.40)
    density = 1000.0
    young = 8.5e4
    nu = 0.40
    mu = young / (2.0 * (1.0 + nu))
    lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    # lame_shift=True in NeDO: lam_eff = lam + mu (actually Stable Neo-Hookean uses mu and lam directly;
    # check gpudata.py jelly_google: E=6e4, nu=0.42 -> mu=21126.76, lam=110915.49, lam+mu=132042.25!)
    lam_eff = lam + mu

    # Compute tet volumes, Dm_inverse, and lumped vertex masses
    r64 = rest.astype(np.float64)
    v0 = r64[tets[:, 0]]
    dm = np.stack([r64[tets[:, 1]] - v0, r64[tets[:, 2]] - v0, r64[tets[:, 3]] - v0], axis=2)  # columns = e0,e1,e2
    det = np.linalg.det(dm)
    assert np.all(det > 1e-11), f"Inverted tet detected! min det = {det.min()}"
    tet_vol = (det / 6.0).astype(np.float32)
    tet_dm_inv = np.linalg.inv(dm).astype(np.float32)  # (T, 3, 3) row-major

    mass = np.zeros(n, dtype=np.float64)
    np.add.at(mass, tets.ravel(), np.repeat(tet_vol * density * 0.25, 4))
    mass = mass.astype(np.float32)

    # Incidence CSR: vertex -> (tet * 4 + corner)
    inc_e = [[] for _ in range(n)]
    for ti, quad in enumerate(tets):
        for c, v in enumerate(quad):
            inc_e[int(v)].append(ti * 4 + c)
    inc_e_ptr, inc_e_flat = csr(inc_e, n)

    # Message-passing graph CSR (tet edges + self-loop)
    nbrs = [[i] for i in range(n)]
    for a, b in graph_edges:
        nbrs[int(a)].append(int(b))
        nbrs[int(b)].append(int(a))
    graph_ptr, graph_flat = csr(nbrs, n)

    # Contact filter: surface vertices within (filter_rings - 1) = 1 edge hop (self included)
    adj = [set([i]) for i in range(n)]
    for a, b in edges:
        adj[int(a)].add(int(b))
        adj[int(b)].add(int(a))
    near_ptr, near_flat = csr([sorted(s) for s in adj], n)

    edge_lens = np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=1)
    dt = 1.0 / 300.0
    query_radius = 0.005
    gamma = 0.85

    arrays = {
        "rest": rest.ravel(),
        "mass": mass,
        "pinned": np.zeros(n, dtype=np.uint32),
        "faces": faces.astype(np.uint32).ravel(),
        "edges": edges.astype(np.uint32).ravel(),
        "tets": tets.astype(np.uint32).ravel(),
        "tetDm": tet_dm_inv.reshape(-1),
        "tetVol": tet_vol,
        "incEPtr": inc_e_ptr,
        "incE": inc_e_flat,
        "graphPtr": graph_ptr,
        "graph": graph_flat,
        "nearPtr": near_ptr,
        "near": near_flat,
    }

    nedo_meta = {
        "name": "google_toys",
        "kind": "tet",
        "numVerts": n,
        "numSurface": total_surf,
        "numFaces": len(faces),
        "numEdges": len(edges),
        "numHinges": 0,
        "numTets": len(tets),
        "elastic": {"mu": float(mu), "lam": float(lam_eff)},
        "physics": {
            "dt": dt, "gravity": 9.81,
            "bodyRadius": 0.002, "bodyStiffness": 10000.0,
            "clothRadius": 0.002, "clothStiffness": 3000.0,
            "frictionEps": 0.01 * dt, "friction": 0.5, "clothFriction": 0.45,
        },
        "solver": {
            "iterations": 15, "queryRadius": query_radius, "gamma": gamma,
            "restExclusion": 0.0025, "edgeEps": 1e-5,
            "maxLogScale": math.log(0.5 * gamma * query_radius),
        },
        "live": {"iterations": 5, "pullStiffness": 65.0, "pullRadius": 0.055},
        "colliders": [{"type": "plane", "c": [0, 0, 0], "n": [0, 1, 0]}],
        "meanEdge": float(edge_lens.mean()),
        "maxEdge": float(edge_lens.max()),
    }

    nedo_size = pack_nedo(nedo_meta, arrays, os.path.join(OUT_DIR, "nedo.bin.gz"))

    # Scene metadata (live-first scene: 1 rest frame + full colorRuns + smoothNormals=True for chubby toys)
    mn = rest[:total_surf].min(0).tolist()
    mx = rest[:total_surf].max(0).tolist()
    scene_json = {
        "name": "google_toys",
        "kind": "tet",
        "liveOnly": True,
        "fps": 30,
        "numFrames": 1,
        "bounds": {"min": mn, "max": mx},
        "camera": {"target": [0.0, 0.16, 0.0], "position": [0.22, 0.54, 1.55]},
        "mesh": {
            "numVerts": total_surf,
            "indices": faces.astype(int).ravel().tolist(),
            "colorRuns": color_runs,
            "groups": groups,
            "smoothNormals": True,
        },
        "bodies": [],
    }
    with open(os.path.join(OUT_DIR, "scene.json"), "w") as fh:
        json.dump(scene_json, fh, separators=(",", ":"))

    # XPBD fallback sim.json (so non-WebGPU browsers can also squish & fling the 4 Google toys!)
    sim_json = {
        "kind": "tet",
        "numSurface": total_surf,
        "rest": [round(float(x), 5) for x in rest.ravel()],
        "tets": tets.astype(int).ravel().tolist(),
        "comp": comp.astype(int).tolist(),
        "pins": [],
        "colliders": [{"type": "plane", "y": 0.0}],
        "params": {
            "gravity": 9.81, "damping": 0.5, "substeps": 4, "iters": 4,
            "stretch": 1e-4, "volume": 1e-5, "friction": 0.5, "pullRadius": 0.06,
        },
    }
    with open(os.path.join(OUT_DIR, "sim.json"), "w") as fh:
        json.dump(sim_json, fh, separators=(",", ":"))

    print(f"Wrote google_toys: {n} verts ({total_surf} surf), {len(tets)} tets, {len(faces)} faces, nedo.bin.gz = {nedo_size // 1024} KB")


if __name__ == "__main__":
    build_google_toys()
