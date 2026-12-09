"""Google-flavoured NeDO scenes.

Every builder returns a dict:
  scene      nedo.scene.Scene
  kind       "cloth" | "tet"
  material / physics / solver   overrides merged onto NeDO's config.yaml
  duration   seconds
  groups     [{"name", "color", "comp": component id}] for the deformable mesh
  body_parts [{"name", "color", "faces": (start, end)}] slices of body_faces (kinematic colliders)
"""

import math
import os

import numpy as np
import torch
import trimesh

import shapes
from nedo.scene import Scene

BLUE, RED, YELLOW, GREEN = "#4285F4", "#EA4335", "#FBBC05", "#34A853"
FONT = os.environ.get("NEDO_FONT", os.path.join(os.path.dirname(__file__), "fonts", "GoogleSans-Bold.ttf"))
DEV = torch.device("cpu")


def T(x, dtype=torch.float32):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=DEV)


def _ground(side, thickness, subdivide=0):
    g = trimesh.creation.box(extents=[side, thickness, side])
    for _ in range(subdivide):
        g = g.subdivide()
    g.apply_translation([0, -thickness / 2, 0])
    return np.asarray(g.vertices), np.asarray(g.faces)


def _grid(n, side, y):
    u = np.linspace(-side / 2, side / 2, n)
    x, z = np.meshgrid(u, u, indexing="ij")
    verts = np.stack((x, np.full_like(x, y), z), -1).reshape(-1, 3)
    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    b = a + n
    tri = np.stack((np.stack((a, b + 1, b), 1), np.stack((a, a + 1, b + 1), 1)), 1).reshape(-1, 3)
    return verts, tri


def _smoothstep5(x):
    x = np.clip(x, 0.0, 1.0)
    return 6 * x**5 - 15 * x**4 + 10 * x**3


# ----------------------------------------------------------------------------- cloth: four colours
def cloth_spin(quick=False):
    """Four Google-coloured silk sheets fall onto a ball on a stand; the ball spins and flares them."""
    n = 19 if quick else 33
    side, radius, gap = 0.95, 0.2, 0.012
    centre_y = 0.62
    colors = [BLUE, RED, YELLOW, GREEN]
    base, tri = _grid(n, side, centre_y + radius + 0.05)
    layers, faces = [], []
    for i in range(4):
        ang = math.radians(22.5 * i)
        c, s = math.cos(ang), math.sin(ang)
        rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        layers.append(base @ rot.T + [0, i * gap, 0])
        faces.append(tri + i * n * n)
    rest = np.concatenate(layers)
    faces = np.concatenate(faces)
    comps = np.repeat(np.arange(4), n * n)

    sphere = trimesh.creation.icosphere(subdivisions=4, radius=radius)
    stand_h = centre_y - radius * 0.9
    up = trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0])  # trimesh cylinders run along z
    stand = trimesh.creation.cylinder(radius=0.016, height=stand_h, sections=20, transform=up)
    stand.apply_translation([0, stand_h / 2, 0])
    foot = trimesh.creation.cylinder(radius=0.12, height=0.012, sections=48, transform=up)
    foot.apply_translation([0, 0.006, 0])
    stand = trimesh.util.concatenate([stand, foot])
    gv, gf = _ground(4.0, 0.1, subdivide=3)
    sv, tv = np.asarray(sphere.vertices), np.asarray(stand.vertices)
    body_faces = np.concatenate((sphere.faces, stand.faces + len(sv), gf + len(sv) + len(tv)))
    sv_t, rest_t = T(sv), T(np.concatenate((tv, gv)))
    offset = T([0, centre_y, 0])
    settle, spin, hold = (0.9, 1.0, 0.4) if quick else (1.3, 2.6, 1.4)
    turns = 2.0

    def body_at(t):
        ang = 2 * math.pi * turns * float(_smoothstep5((t - settle) / spin))
        c, s = math.cos(ang), math.sin(ang)
        rot = T([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        return torch.cat((sv_t @ rot.T + offset, rest_t))

    duration = settle + spin + hold
    scene = Scene.procedural(
        rest=T(rest), faces=T(faces, torch.long), positions=T(rest), velocity=T(np.zeros_like(rest)),
        components=comps, body_faces=T(body_faces, torch.long), times=np.array([0.0, duration]),
        body_at=body_at, device=DEV,
    )
    ns, nt = len(sphere.faces), len(stand.faces)
    return {
        "scene": scene, "kind": "cloth", "duration": duration,
        "material": {"density": 0.4, "tri_ke": 20.0, "tri_ka": 40.0, "edge_ke": 0.003,
                     "friction": 1.0, "cloth_friction": 0.6},
        "physics": {"body_contact_stiffness": 4000.0}, "solver": {"iterations": 15},
        "groups": [{"name": nm, "color": col, "comp": i} for i, (nm, col) in
                   enumerate(zip(["blue", "red", "yellow", "green"], colors))],
        "body_parts": [{"name": "ball", "color": "#F1F3F4", "faces": (0, ns)},
                       {"name": "stand", "color": "#5F6368", "faces": (ns, ns + nt)},
                       {"name": "ground", "color": "#FFFFFF", "faces": (ns + nt, len(body_faces)), "ground": True}],
        "camera": {"target": [0, 0.45, 0], "position": [1.5, 1.1, 1.75]},
    }


# ----------------------------------------------------------------------------- jelly letters
def _rot(axis, deg):
    return trimesh.transformations.rotation_matrix(math.radians(deg), np.eye(3)[axis])[:3, :3]


def jelly_google(quick=False):
    """Soft 'Google' letters drop one after another, squash on the floor and wobble."""
    word = "Google"
    colors = [BLUE, RED, YELLOW, BLUE, GREEN, RED]
    height, depth = 0.24, 0.12
    res = 9 if quick else 13
    rng = np.random.default_rng(7)
    verts, tets, comps = [], [], []
    off = 0
    pieces = []
    for i, ch in enumerate(word):
        v, t, adv = shapes.glyph_tets(FONT, ch, height, depth, layers=3, resolution=res)
        pieces.append((v, t, adv))
    total = sum(p[2] for p in pieces) + 0.03 * (len(word) - 1)
    x = -total / 2
    for i, (v, t, adv) in enumerate(pieces):
        rot = _rot(0, rng.uniform(-5, 5)) @ _rot(2, rng.uniform(-6, 6)) @ _rot(1, rng.uniform(-10, 10))
        v = v @ rot.T
        v[:, 0] += x + adv / 2
        v[:, 1] += 0.10 + 0.11 * i - v[:, 1].min()
        x += adv + 0.03
        verts.append(v)
        tets.append(t + off)
        comps.append(np.full(len(t), i))
        off += len(v)
    verts = np.concatenate(verts)
    tets = np.concatenate(tets)
    tet_comp = np.concatenate(comps)
    vert_comp = np.zeros(len(verts), dtype=np.int64)
    vert_comp[tets.ravel()] = np.repeat(tet_comp, 4)

    gv, gf = _ground(4.0, 0.5)
    gv_t = T(gv)
    duration = 2.0 if quick else 4.0
    scene = Scene.procedural(
        rest=T(verts), positions=T(verts), velocity=T(np.zeros_like(verts)), components=vert_comp,
        body_faces=T(gf, torch.long), times=np.array([0.0, duration]), body_at=lambda _t: gv_t,
        device=DEV, tets=T(tets, torch.long), tet_components=tet_comp,
    )
    return {
        "scene": scene, "kind": "tet", "duration": duration,
        "material": {"density": 1000.0, "young_modulus": 6.0e4, "poisson_ratio": 0.42, "friction": 0.5,
                     "lame_shift": True},
        "physics": {"body_contact_stiffness": 1.0e4},
        "solver": {"iterations": 15, "reuse_contacts": True, "dat": True, "query_radius": 0.005,
                   "dat_gamma": 0.85, "rest_exclusion_radius": 0.0025, "filter_rings": 2},
        "groups": [{"name": f"{ch}{i}", "color": colors[i], "comp": i} for i, ch in enumerate(word)],
        "body_parts": [{"name": "ground", "color": "#FFFFFF", "faces": (0, len(gf)), "ground": True}],
        "camera": {"target": [0, 0.13, 0], "position": [0.45, 0.5, 1.75]},
    }


# ----------------------------------------------------------------------------- curtain reveal
def curtain_reveal(quick=False):
    """Two velvet curtain panels slide open on their rail and gather into pleats, revealing a G."""
    nx, ny = (16, 22) if quick else (34, 46)
    w, h, top = 0.62, 1.0, 1.12
    panels, faces, comps, pins = [], [], [], []
    xs = np.linspace(0, w, nx)
    ys = np.linspace(top, top - h, ny)
    for side in (-1, 1):
        # panel spans x in [0.005, w] mirrored; column 0 sits at the middle seam
        X, Y = np.meshgrid(side * (0.006 + xs), ys, indexing="xy")
        v = np.stack([X, Y, np.zeros_like(X)], -1).reshape(-1, 3)
        idx = np.arange(nx * ny).reshape(ny, nx)
        a, b = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel()
        tri = np.concatenate([np.stack([a, b, a + 1], 1), np.stack([a + 1, b, b + 1], 1)])
        if side < 0:
            tri = tri[:, ::-1]
        off = sum(len(p) for p in panels)
        panels.append(v)
        faces.append(tri + off)
        comps.append(np.full(len(v), 0 if side < 0 else 1))
        pins.append(idx[0] + off)
    rest = np.concatenate(panels)
    faces = np.concatenate(faces)
    comps = np.concatenate(comps)
    pin_ids = np.concatenate(pins)
    pin_mask = np.zeros(len(rest), dtype=bool)
    pin_mask[pin_ids] = True
    pin_ids_sorted = np.nonzero(pin_mask)[0]
    start = rest[pin_ids_sorted].copy()
    side = np.sign(start[:, 0])
    col = np.zeros(len(pin_ids_sorted), dtype=np.int64)
    for k, pid in enumerate(pin_ids_sorted):
        col[k] = (pid % (nx * ny)) % nx
    outer = side * (0.006 + w)
    gathered = 0.15
    settle, slide, hold = (0.4, 1.0, 0.6) if quick else (0.6, 2.4, 1.6)

    def pins_at(t):
        u = float(_smoothstep5((t - settle) / slide))
        x = outer + (start[:, 0] - outer) * (1 - u * (1 - gathered / w))
        # curtain rings pull the heading into soft alternating pleats as it gathers
        # triangle wave with a 4-ring period; neighbouring rings stay closer than their rest spacing
        z = u * 0.03 * (np.abs((col % 4) - 2) / 2.0 - 0.5)
        return T(np.stack([x, start[:, 1], z], 1))

    # the four-colour G stands behind the curtain
    g_verts, g_faces, g_parts = [], [], []
    off = 0
    for color, poly in shapes.g_logo_pieces(radius=1.0, thickness=0.34):
        v, f = shapes.extrude_shape(poly, 0.16, 0.004)
        v = v * 0.28 + [0, 0.282, -0.46]
        g_parts.append({"name": f"g-{color}", "color": color, "faces": (len(np.concatenate(g_faces)) if g_faces else 0,
                        (len(np.concatenate(g_faces)) if g_faces else 0) + len(f))})
        g_verts.append(v)
        g_faces.append(f + off)
        off += len(v)
    # curtain rail with two coloured finials (visual only: the cloth hangs from its pins)
    rail_len = 2 * (w + 0.12)
    extras = [("rail", "#5F6368", trimesh.creation.cylinder(radius=0.011, height=rail_len, sections=24,
                                                            transform=trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))),
              ("finial-l", YELLOW, trimesh.creation.icosphere(2, radius=0.03)),
              ("finial-r", GREEN, trimesh.creation.icosphere(2, radius=0.03))]
    shift = {"rail": [0, top + 0.03, 0], "finial-l": [-rail_len / 2, top + 0.03, 0], "finial-r": [rail_len / 2, top + 0.03, 0]}
    for name, color, mesh in extras:
        first = sum(len(f) for f in g_faces)
        g_parts.append({"name": name, "color": color, "faces": (first, first + len(mesh.faces))})
        g_verts.append(np.asarray(mesh.vertices) + shift[name])
        g_faces.append(np.asarray(mesh.faces) + off)
        off += len(mesh.vertices)
    gv, gf = _ground(4.0, 0.1, subdivide=3)
    body_v = np.concatenate(g_verts + [gv])
    body_f = np.concatenate(g_faces + [gf + off])
    body_t = T(body_v)
    duration = settle + slide + hold
    scene = Scene.procedural(
        rest=T(rest), faces=T(faces, torch.long), positions=T(rest), velocity=T(np.zeros_like(rest)),
        components=comps, body_faces=T(body_f, torch.long), times=np.array([0.0, duration]),
        body_at=lambda _t: body_t, pin_mask=T(pin_mask, torch.bool), pins_at=pins_at,
        prescribe_before_step=True, device=DEV,
    )
    nG = sum(len(f) for f in g_faces)
    return {
        "scene": scene, "kind": "cloth", "duration": duration,
        "material": {"density": 0.5, "tri_ke": 25.0, "tri_ka": 40.0, "edge_ke": 0.006, "cloth_friction": 0.5},
        "physics": {}, "solver": {"iterations": 15},
        "groups": [{"name": "left", "color": BLUE, "comp": 0}, {"name": "right", "color": BLUE, "comp": 1}],
        "body_parts": g_parts + [{"name": "ground", "color": "#FFFFFF", "faces": (nG, len(body_f)), "ground": True}],
        "camera": {"target": [0, 0.56, 0], "position": [0.5, 0.8, 3.0]},
    }


SCENES = {"cloth_spin": cloth_spin, "jelly_google": jelly_google, "curtain_reveal": curtain_reveal}
