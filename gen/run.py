"""Simulate one demo scene with NeDO (on CPU) and save the rollout.

  python run.py cloth_spin [--quick] [--weights nedo/checkpoints/2026-12-08.pt]

Writes raw/<scene>.npz with 30 fps frames of the deformable mesh and the kinematic bodies.
"""
import argparse
import json
import os
import time
from dataclasses import replace

import cpu_patch  # noqa: F401  (must come first: patches NeDO for the CPU)
import numpy as np
import torch

from nedo.config import TetMaterial, inference_weights, load_checkpoint, load_config
from nedo.model import ModelBuilder, TetModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.solver.solver import Solver
from nedo.state import Control, State

import scenes

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", choices=sorted(scenes.SCENES))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--weights", default=os.path.join(cpu_patch.NEDO_ROOT, "checkpoints", "2026-12-08.pt"))
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    spec = scenes.SCENES[args.scene](quick=args.quick)
    scene = spec["scene"]
    config = load_config(os.path.join(cpu_patch.NEDO_ROOT, "config.yaml"))
    config = replace(
        config,
        physics=replace(config.physics, **spec["physics"]),
        solver=replace(config.solver, cuda_graph=False, **spec["solver"]),
    )
    if spec["kind"] == "cloth":
        material = replace(config.material, **spec["material"])
        model = ModelBuilder(scene.rest, scene.faces, pinned=scene.pin_mask).build(
            material, config.physics, filter_rings=config.solver.filter_rings)
        surface_faces = scene.faces
    else:
        model = TetModelBuilder(scene.rest, scene.tets, pinned=scene.pin_mask).build(
            TetMaterial(**spec["material"]), config.physics, filter_rings=config.solver.filter_rings)
        surface_faces = model.faces

    weights = inference_weights(load_checkpoint(args.weights))
    network = LearnedOptimizer(**weights["config"]["network"]).eval()
    network.load_state_dict(weights["network"])
    solver = Solver(model, network, scene.body_faces, config=config.solver,
                    prescribe_pins=scene.prescribe_before_step)

    dt = config.physics.dt
    stride = max(1, round(1.0 / (args.fps * dt)))
    steps = int(round(spec["duration"] / dt))
    state = State(scene.positions.clone(), scene.velocity.clone())
    previous_body = scene.body_at(0.0)
    frames = [state.positions.numpy().copy()]
    bodies = [previous_body.numpy().copy()]
    print(f"{args.scene}: {len(scene.rest)} verts, {steps} steps of {dt:.5f}s, saving every {stride}", flush=True)
    started = time.time()
    for frame in range(1, steps + 1):
        t = frame * dt
        body = scene.body_at(t)
        pins = scene.pins_at(t) if solver.has_pins else None
        with torch.no_grad():
            solver.step_many(state, [Control(previous_body, body, pins, None)])
        previous_body = body
        if not torch.isfinite(state.positions).all():
            raise RuntimeError(f"non-finite positions at step {frame}")
        if frame % stride == 0:
            frames.append(state.positions.numpy().copy())
            bodies.append(body.numpy().copy())
        if frame % 150 == 0:
            ratio = model.edge_ratios(state.positions)
            el = time.time() - started
            print(f"  step {frame}/{steps}  t={t:.2f}s  edge_max={float(ratio.max()):.2f}  "
                  f"miny={float(state.positions[:, 1].min()):.4f}  {el:.0f}s elapsed, "
                  f"eta {el / frame * (steps - frame):.0f}s", flush=True)

    os.makedirs(os.path.join(HERE, "raw"), exist_ok=True)
    out = os.path.join(HERE, "raw", f"{args.scene}{'_quick' if args.quick else ''}.npz")
    meta = {k: spec[k] for k in ("kind", "groups", "body_parts", "camera", "duration")}
    vert_comp = np.asarray(scene.components)
    face_comp = vert_comp[surface_faces[:, 0].numpy()]
    np.savez_compressed(
        out,
        positions=np.stack(frames).astype(np.float32),
        body_positions=np.stack(bodies).astype(np.float32),
        faces=surface_faces.numpy().astype(np.int32),
        face_comp=face_comp.astype(np.int32),
        body_faces=scene.body_faces.numpy().astype(np.int32),
        fps=np.float32(1.0 / (stride * dt)),
        meta=json.dumps(meta),
    )
    print(f"saved {out} ({len(frames)} frames) in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
