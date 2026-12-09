"""Export what the in-browser live solver needs, next to each baked scene.

  python simdata.py            -> ../data/<scene>/sim.json for every scene

The live mode (live.js) restarts the simulation from whatever frame is on screen with a small
XPBD solver. Cloth rest shapes are frame 0 of the bake, so cloth only needs its pins and the
analytic colliders. The jelly letters also need their tetrahedra: the bake keeps surface
vertices only, so the interior vertices are appended after them here.
"""
import json
import math
import os

import numpy as np

import shapes

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = os.path.join(HERE, "fonts", "GoogleSans-Bold.ttf")


def _rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m = np.eye(3)
    m[i, i] = c; m[i, j] = -s; m[j, i] = s; m[j, j] = c
    return m


def jelly():
    # mirrors scenes.jelly_google (same seed, same order) without importing NeDO
    word, height, depth, res = "Google", 0.24, 0.12, 13
    rng = np.random.default_rng(7)
    pieces = [shapes.glyph_tets(FONT, ch, height, depth, layers=3, resolution=res) for ch in word]
    total = sum(p[2] for p in pieces) + 0.03 * (len(word) - 1)
    x = -total / 2
    verts, tets, comps, off = [], [], [], 0
    for i, (v, t, adv) in enumerate(pieces):
        rot = _rot(0, rng.uniform(-5, 5)) @ _rot(2, rng.uniform(-6, 6)) @ _rot(1, rng.uniform(-10, 10))
        v = v @ rot.T
        v[:, 0] += x + adv / 2
        v[:, 1] += 0.10 + 0.11 * i - v[:, 1].min()
        x += adv + 0.03
        verts.append(v); tets.append(t + off); comps.append(np.full(len(v), i)); off += len(v)
    verts, tets, comps = np.concatenate(verts), np.concatenate(tets), np.concatenate(comps)

    raw = np.load(os.path.join(HERE, "raw", "jelly_google.npz"))
    err = np.abs(raw["positions"][0] - verts).max()
    assert err < 1e-4, f"rebuilt jelly does not match the bake ({err})"
    used = np.unique(raw["faces"])
    order = np.concatenate([used, np.setdiff1d(np.arange(len(verts)), used)])
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    return {
        "kind": "tet", "numSurface": int(len(used)), "numVerts": int(len(verts)),
        "rest": np.round(verts[order], 5).ravel().tolist(),
        "comp": comps[order].tolist(),
        "tets": inv[tets].ravel().tolist(),
        "colliders": [],
        "params": {"edgeCompliance": 2e-6, "volCompliance": 0.0, "shapeStiffness": 0.02, "damping": 0.6, "friction": 0.7,
                   "thickness": 0.0, "selfRadius": 0.013, "grabRadius": 0.035},
    }


def cloth_spin():
    radius, centre_y = 0.2, 0.62
    stand_h = centre_y - radius * 0.9
    return {
        "kind": "cloth", "pins": [],
        "colliders": [{"type": "sphere", "c": [0, centre_y, 0], "r": radius},
                      {"type": "cylY", "c": [0, 0, 0], "r": 0.016, "y0": 0.0, "y1": stand_h},
                      {"type": "cylY", "c": [0, 0, 0], "r": 0.12, "y0": 0.0, "y1": 0.012}],
        "params": {"bendCompliance": 0.5, "compressCompliance": 2e-5, "stacked": True, "clothFriction": 2.0, "damping": 0.25, "friction": 0.6, "thickness": 0.004,
                   "selfRadius": 0.011, "grabRadius": 0.06, "grabStiffness": 0.2},
    }


def curtain_reveal():
    nx, ny = 34, 46
    pins = list(range(nx)) + [nx * ny + k for k in range(nx)]
    return {
        "kind": "cloth", "pins": pins,
        "colliders": [{"type": "cylZ", "c": [0, 0.282, -0.46], "r": 0.28, "z0": -0.0224, "z1": 0.0224}],
        "params": {"bendCompliance": 0.05, "compressCompliance": 1e-3, "damping": 0.35, "friction": 0.5, "thickness": 0.004,
                   "selfRadius": 0.009, "grabRadius": 0.07, "grabStiffness": 0.25},
    }


if __name__ == "__main__":
    for name, fn in (("cloth_spin", cloth_spin), ("curtain_reveal", curtain_reveal), ("jelly_google", jelly)):
        doc = fn()
        path = os.path.join(HERE, "..", "data", name, "sim.json")
        with open(path, "w") as fh:
            json.dump(doc, fh, separators=(",", ":"))
        print(name, os.path.getsize(path) // 1024, "KB", {k: (len(v) if isinstance(v, list) else v)
                                                        for k, v in doc.items() if k not in ("params",)})
