"""Bake raw/<scene>.npz into compact web assets for the three.js player.

Output: ../data/<scene>/scene.json   topology, colours, camera, static body geometry
        ../data/<scene>/frames.bin.gz gzip'd int16 frames

frames.bin layout (before gzip): little-endian int16, frame-major. Each frame holds the deformable
surface vertices, then every moving body part's vertices, xyz interleaved. Frame 0 is absolute;
later frames store the wrapping int16 difference from the previous frame (smooth motion -> tiny
deltas -> gzip compresses well). Dequantize: p = min + q / 32767 * (max - min), per axis.

  python bake.py raw/cloth_spin.npz cloth_spin
"""
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def compact(faces):
    used = np.unique(faces)
    remap = -np.ones(faces.max() + 1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return used, remap[faces]


def bake(npz_path, name):
    raw = np.load(npz_path)
    meta = json.loads(str(raw["meta"]))
    P = raw["positions"]          # (F, N, 3)
    B = raw["body_positions"]     # (F, M, 3)
    faces = raw["faces"]
    face_comp = raw["face_comp"]
    body_faces = raw["body_faces"]

    used, sfaces = compact(faces)
    surf = P[:, used]
    vcomp = np.zeros(len(used), dtype=np.int64)
    vcomp[sfaces.ravel()] = np.repeat(face_comp, 3)
    comp_color = {g["comp"]: g["color"] for g in meta["groups"]}

    parts, moving = [], []
    for part in meta["body_parts"]:
        if part.get("ground"):
            continue
        f = body_faces[part["faces"][0]:part["faces"][1]]
        pused, pfaces = compact(f)
        frames = B[:, pused]
        is_static = np.abs(frames - frames[:1]).max() < 1e-7
        parts.append({"name": part["name"], "color": part["color"], "static": bool(is_static),
                      "indices": pfaces.ravel().tolist(), "numVerts": int(len(pused)), "frames": frames})
        if not is_static:
            moving.append(frames)

    every = [surf] + [p["frames"] for p in parts]
    mins = np.min([a.min(axis=(0, 1)) for a in every], axis=0).astype(np.float64)
    maxs = np.max([a.max(axis=(0, 1)) for a in every], axis=0).astype(np.float64)
    span = np.where(maxs - mins < 1e-9, 1.0, maxs - mins)

    def q(a):
        return np.round((a.astype(np.float64) - mins) / span * 32767.0).astype("<i2")

    stream = np.concatenate([q(surf)] + [q(m) for m in moving], axis=1)  # (F, V, 3)
    deltas = stream.copy().view(np.uint16)
    deltas[1:] = stream[1:].view(np.uint16) - stream[:-1].view(np.uint16)
    out = os.path.join(HERE, "..", "data", name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "frames.bin.gz"), "wb") as fh:
        fh.write(gzip.compress(deltas.astype("<u2").tobytes(), 9))

    doc = {
        "fps": float(raw["fps"]),
        "numFrames": int(P.shape[0]),
        "kind": meta["kind"],
        "bounds": {"min": mins.tolist(), "max": maxs.tolist()},
        "camera": meta.get("camera"),
        "mesh": {"numVerts": int(len(used)), "indices": sfaces.ravel().tolist(),
                 "colors": [comp_color[int(c)] for c in vcomp], "groups": meta["groups"]},
        "bodies": [{k: v for k, v in p.items() if k != "frames"} |
                   ({"positions": q(p["frames"][0]).ravel().tolist()} if p["static"] else {})
                   for p in parts],
    }
    # run-length the per-vertex colour list (it is grouped by component)
    cols = doc["mesh"].pop("colors")
    runs = []
    for c in cols:
        if runs and runs[-1][0] == c:
            runs[-1][1] += 1
        else:
            runs.append([c, 1])
    doc["mesh"]["colorRuns"] = runs
    with open(os.path.join(out, "scene.json"), "w") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    size = os.path.getsize(os.path.join(out, "frames.bin.gz")) / 1e6
    print(f"{name}: {len(used)} surface verts, {len(parts)} bodies ({len(moving)} moving), "
          f"{P.shape[0]} frames @ {doc['fps']:g} fps, frames.bin.gz {size:.2f} MB")


if __name__ == "__main__":
    bake(sys.argv[1], sys.argv[2])
