"""Export what the in-browser WebGPU NeDO solver (../nedo-gpu.js) needs.

  NEDO_ROOT=/path/to/nedo python gpudata.py

Writes
  ../data/nedo_weights.bin.gz    the 114K network parameters (float32) after a small JSON index
  ../data/<scene>/nedo.bin.gz    rest geometry, masses, element tables, graph and filter CSRs,
                                 material and solver settings for every scene

The model is built with NeDO's own ModelBuilder / TetModelBuilder and the same material and solver
settings as the offline bake (scenes.py + run.py), so the browser solves the same incremental
potential. The kinematic body meshes of the bake are replaced by analytic shapes (plane, sphere,
capped cylinders) that the shader queries directly.

Container layout (gzip of, little endian):  u32 json_length | json | pad to 4 | arrays...
the JSON lists every array as {name: [dtype, offset_in_bytes, length]} relative to the array block.
"""
import gzip
import json
import math
import os
import struct
from dataclasses import replace

import cpu_patch  # noqa: F401
import numpy as np
import torch

from nedo.config import Material, PhysicsConfig, TetMaterial, inference_weights, load_checkpoint, load_config
from nedo.model import ModelBuilder, TetModelBuilder

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

# material / physics / solver of each bake (copied from scenes.py so that this script does not
# have to rebuild the scenes)
SPECS = {
    "cloth_spin": {
        "kind": "cloth",
        "material": {"density": 0.4, "tri_ke": 20.0, "tri_ka": 40.0, "edge_ke": 0.003, "friction": 1.0, "cloth_friction": 0.6},
        "physics": {"body_contact_stiffness": 4000.0},
        "solver": {"iterations": 15},
        "live": {"iterations": 5, "pullStiffness": 3.0, "pullRadius": 0.05},
    },
    "curtain_reveal": {
        "kind": "cloth",
        "material": {"density": 0.5, "tri_ke": 25.0, "tri_ka": 40.0, "edge_ke": 0.006, "cloth_friction": 0.5},
        "physics": {},
        "solver": {"iterations": 15},
        "live": {"iterations": 5, "pullStiffness": 3.0, "pullRadius": 0.06},
    },
    "jelly_google": {
        "kind": "tet",
        "material": {"density": 1000.0, "young_modulus": 6.0e4, "poisson_ratio": 0.42, "friction": 0.5, "lame_shift": True},
        "physics": {"body_contact_stiffness": 1.0e4},
        "solver": {"iterations": 15, "reuse_contacts": True, "dat": True, "query_radius": 0.005,
                   "dat_gamma": 0.85, "rest_exclusion_radius": 0.0025, "filter_rings": 2},
        "live": {"iterations": 5, "pullStiffness": 40.0, "pullRadius": 0.03},
    },
}


def colliders(name):
    """Analytic stand-ins for the body meshes of each bake (same sizes as scenes.py)."""
    ground = {"type": "plane", "c": [0, 0, 0], "n": [0, 1, 0]}
    if name == "cloth_spin":
        radius, centre_y = 0.2, 0.62
        stand_h = centre_y - radius * 0.9
        return [{"type": "sphere", "c": [0, centre_y, 0], "r": radius, "spin": True},
                {"type": "cylY", "c": [0, 0, 0], "r": 0.016, "y0": 0.0, "y1": stand_h},
                {"type": "cylY", "c": [0, 0, 0], "r": 0.12, "y0": 0.0, "y1": 0.012},
                ground]
    if name == "curtain_reveal":
        return [{"type": "cylZ", "c": [0, 0.282, -0.46], "r": 0.28, "z0": -0.0224, "z1": 0.0224}, ground]
    return [ground]


def csr(lists, n):
    ptr = np.zeros(n + 1, np.uint32)
    ptr[1:] = np.cumsum([len(x) for x in lists])
    flat = np.fromiter((v for x in lists for v in x), np.uint32, count=int(ptr[-1]))
    return ptr, flat


def build(name):
    spec = SPECS[name]
    config = load_config(os.path.join(cpu_patch.NEDO_ROOT, "config.yaml"))
    physics = replace(config.physics, **spec["physics"])
    solver = replace(config.solver, cuda_graph=False, **spec["solver"])
    sim = json.load(open(os.path.join(DATA, name, "sim.json")))
    scene = json.load(open(os.path.join(DATA, name, "scene.json")))
    if spec["kind"] == "cloth":
        raw = np.load(os.path.join(HERE, "raw", f"{name}.npz"))
        rest = raw["positions"][0].astype(np.float32)
        faces = np.asarray(scene["mesh"]["indices"], np.int64).reshape(-1, 3)
        assert np.array_equal(faces, raw["faces"]), "scene.json faces differ from the bake"
        pinned = np.zeros(len(rest), bool)
        pinned[np.asarray(sim["pins"], np.int64)] = True
        material = replace(config.material, **spec["material"])
        model = ModelBuilder(torch.tensor(rest), torch.tensor(faces), pinned=torch.tensor(pinned)).build(
            material, physics, filter_rings=solver.filter_rings)
        n_surface = len(rest)
    else:
        rest = np.asarray(sim["rest"], np.float32).reshape(-1, 3)
        tets = np.asarray(sim["tets"], np.int64).reshape(-1, 4)
        material = TetMaterial(**spec["material"])
        model = TetModelBuilder(torch.tensor(rest), torch.tensor(tets)).build(
            material, physics, filter_rings=solver.filter_rings)
        n_surface = int(sim["numSurface"])
        assert int(model.faces.max()) < n_surface, "surface faces must use the leading surface vertices"

    n = len(rest)
    f = model.faces.numpy().astype(np.int64)
    e = model.edges.numpy().astype(np.int64)
    arrays = {
        "rest": rest.ravel(),
        "mass": model.vertex_mass.numpy().astype(np.float32),
        "pinned": model.pinned.numpy().astype(np.uint32),
        "faces": f.astype(np.uint32).ravel(),
        "edges": e.astype(np.uint32).ravel(),
    }

    # element incidence per vertex, for gathering elastic gradients without float atomics
    if spec["kind"] == "cloth":
        h = model.bending_indices.numpy().astype(np.int64)
        arrays["hinges"] = h.astype(np.uint32).ravel()
        arrays["bendW"] = model.bending_weight.numpy().astype(np.float32)
        dm = model.dm_inverse.numpy().astype(np.float32)  # (F, 2, 2)
        arrays["dm"] = dm.reshape(-1)  # row-major dm00 dm01 dm10 dm11
        arrays["area"] = model.face_area.numpy().astype(np.float32)
        inc_e = [[] for _ in range(n)]
        for fi, tri in enumerate(f):
            for c, v in enumerate(tri):
                inc_e[v].append(fi * 4 + c)
        inc_h = [[] for _ in range(n)]
        for hi, quad in enumerate(h):
            for c, v in enumerate(quad):
                inc_h[v].append(hi * 4 + c)
        arrays["incEPtr"], arrays["incE"] = csr(inc_e, n)
        arrays["incHPtr"], arrays["incH"] = csr(inc_h, n)
        mu = material.tri_ke
        bulk = material.tri_ka + material.tri_ke
        slope = (bulk * (1e-10 - 1) - material.tri_ke) / 2e-10
        elastic = {"mu": mu, "bulk": bulk, "slope": slope}
        friction = material.friction
        cloth_friction = material.friction if material.cloth_friction is None else material.cloth_friction
        graph_edges = e
    else:
        t = model.tets.numpy().astype(np.int64)
        arrays["tets"] = t.astype(np.uint32).ravel()
        arrays["tetDm"] = model.tet_dm_inverse.numpy().astype(np.float32).reshape(-1)  # row-major 3x3
        arrays["tetVol"] = model.tet_volume.numpy().astype(np.float32)
        inc_e = [[] for _ in range(n)]
        for ti, quad in enumerate(t):
            for c, v in enumerate(quad):
                inc_e[v].append(ti * 4 + c)
        arrays["incEPtr"], arrays["incE"] = csr(inc_e, n)
        mu, lam = material.lame
        elastic = {"mu": mu, "lam": lam}
        friction = material.friction
        cloth_friction = material.friction if material.cloth_friction is None else material.cloth_friction
        graph_edges = model.graph_edges.numpy().astype(np.int64)

    # message-passing graph: both edge directions plus self loops (MeshGraph.build)
    nbrs = [[i] for i in range(n)]
    for a, b in graph_edges:
        nbrs[a].append(int(b))
        nbrs[b].append(int(a))
    # MeshGraph.build orders neighbours by destination with a stable sort of (edges, flipped, loops);
    # the mean does not depend on the order
    arrays["graphPtr"], arrays["graph"] = csr(nbrs, n)

    # contact filter: vertices within (filter_rings - 1) edge hops, self included (topology.contact_filter_keys)
    adj = [set([i]) for i in range(n)]
    for a, b in e:
        adj[a].add(int(b))
        adj[b].add(int(a))
    near = [set([i]) for i in range(n)]
    for _ in range(solver.filter_rings - 1):
        near = [set().union(*(adj[j] for j in s)) for s in near]
    arrays["nearPtr"], arrays["near"] = csr([sorted(s) for s in near], n)

    dt = physics.dt
    meta = {
        "name": name,
        "kind": spec["kind"],
        "numVerts": n,
        "numSurface": n_surface,
        "numFaces": len(f),
        "numEdges": len(e),
        "numHinges": int(len(arrays.get("bendW", []))),
        "numTets": int(len(arrays.get("tetVol", []))),
        "elastic": elastic,
        "physics": {
            "dt": dt, "gravity": physics.gravity,
            "bodyRadius": physics.body_contact_radius, "bodyStiffness": physics.body_contact_stiffness,
            "clothRadius": physics.cloth_contact_radius, "clothStiffness": physics.cloth_contact_stiffness,
            "frictionEps": physics.friction_eps * dt, "friction": friction, "clothFriction": cloth_friction,
        },
        "solver": {
            "iterations": solver.iterations, "queryRadius": solver.query_radius, "gamma": solver.dat_gamma,
            "restExclusion": solver.rest_exclusion_radius, "edgeEps": solver.edge_eps,
            "maxLogScale": math.log(0.5 * solver.dat_gamma * solver.query_radius),
        },
        "live": spec["live"],
        "colliders": colliders(name),
        "meanEdge": float(model.rest_edge_length.mean()),
        "maxEdge": float(model.rest_edge_length.max()),
    }
    return meta, arrays


def pack(meta, arrays, path):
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
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "wb") as fh:
        fh.write(struct.pack("<I", len(head)))
        fh.write(head)
        for b in blobs:
            fh.write(b)
    return os.path.getsize(path)


def weights():
    ckpt = inference_weights(load_checkpoint(os.path.join(cpu_patch.NEDO_ROOT, "checkpoints", "2026-12-08.pt")))
    net = ckpt["config"]["network"]
    assert net["depth"] == 1, "the shaders implement one graph block"
    arrays = {}
    for key, value in ckpt["network"].items():
        arrays[key] = value.detach().float().numpy().ravel().astype(np.float32)
    meta = {"network": net, "shapes": {k: list(v.shape) for k, v in ckpt["network"].items()}}
    return meta, arrays


if __name__ == "__main__":
    meta, arrays = weights()
    size = pack(meta, arrays, os.path.join(DATA, "nedo_weights.bin.gz"))
    print("weights", size // 1024, "KB", sum(a.size for a in arrays.values()), "params")
    for name in SPECS:
        meta, arrays = build(name)
        size = pack(meta, arrays, os.path.join(DATA, name, "nedo.bin.gz"))
        print(name, size // 1024, "KB", {k: meta[k] for k in ("numVerts", "numSurface", "numFaces", "numEdges", "numHinges", "numTets")})
