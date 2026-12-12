# NeDO Playground

Cloth and soft-body scenes solved by **NeDO**, the *Neural Deformable Optimizer*
(Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, Anka He Chen, 2026;
[project page](https://zhoujingyu.com/nedo/), [code](https://github.com/zhojyu/nedo), Apache-2.0).
NeDO replaces the Newton or Gauss–Seidel inner loop of an implicit-Euler cloth solver with a
110K-parameter graph network that iteratively minimises the incremental potential.

Each scene is simulated offline with the released checkpoint and baked into a compact clip.
`index.html` replays it with three.js. Nothing runs server-side.

**Play with it** (live mode) picks up whatever frame is on screen and keeps solving it with
**the same NeDO network, live on your GPU** (`nedo-gpu.js`, WebGPU). Drag to pull the cloth or
the letters; the pull is a soft spring added to NeDO's incremental potential, so the network
itself resolves it every frame. The chips set the number of NeDO iterations per step (5/10/20)
and an extra velocity damping.

The WebGPU port is written from the Apache-2.0 reference and follows it kernel by kernel:

- incremental potential: inertia, gravity, analytic collider contact and friction, StVK-style
  cloth stretching with dihedral bending, or Stable Neo-Hookean tets
- cloth self contact: vertex–triangle and edge–edge pairs from a GPU spatial hash, refreshed
  only when a vertex leaves its DAT budget sphere (indirect dispatch, no CPU round trip)
- the 113,574-parameter graph network (9-D features, one GNN block, global scale controller),
  run in WGSL with shared-memory tiles; weights stream in once (`data/nedo_weights.bin.gz`)
- DAT (divide-and-truncate) safeguards on every proposal and on the step predictor, so no
  step can tunnel through a sheet
- fixed-point atomics for the contact gradient scatter, gathers for everything else

Checked against the PyTorch reference step by step: positions agree to ~1e-7 m, the
learned log step sizes to 1e-5, and the contact pair sets are identical. Speed depends on the
GPU; the status line under the scene shows the real-time factor and GPU ms per step. Without WebGPU, or with
`?xpbd` in the URL, live mode falls back to the small XPBD solver in `live.js`.

| scene | what | mesh |
|---|---|---|
| `cloth_spin` | four silk sheets in Google colours drape over a ball on a stand; it spins two turns and flares them | 4 × 33² cloth verts |
| `curtain_reveal` | two velvet panels slide open on a rail, gathering into pleats, revealing the G | 2 × 34×46 cloth verts, pinned heading |
| `jelly_google` | Google Sans letters, tetrahedralised, drop and wobble | ~2.5k verts, ~8.4k tets |

## Regenerating

NeDO ships for CUDA. `gen/cpu_patch.py` makes the **unmodified** NeDO repository run on a CPU:
it swaps the Warp launcher's CUDA stream path, falls back from the fused Triton network to the
plain PyTorch one, and replaces the Triton spatial-hash contact query with a KD-tree broad phase
plus a vectorised narrow phase that returns the same contact pairs.

```bash
cd gen
git clone https://github.com/zhojyu/nedo            # or point NEDO_ROOT at a checkout
python -m venv .venv && . .venv/bin/activate
pip install torch warp-lang numpy scipy pyyaml trimesh fonttools triangle shapely
mkdir -p fonts   # put GoogleSans-Bold.ttf here (from Google Fonts), or set NEDO_FONT

python run.py jelly_google      # ~5 min on 2 CPU cores
python run.py curtain_reveal    # ~7 min
python run.py cloth_spin        # ~25 min on 4 cores
python bake.py raw/jelly_google.npz jelly_google   # -> data/jelly_google/
python simdata.py                                  # -> data/*/sim.json (XPBD fallback)
python gpudata.py                                  # -> data/*/nedo.bin.gz + data/nedo_weights.bin.gz
```

`--quick` runs a coarse, short version of a scene for iteration.

## Files

```
gen/cpu_patch.py   CPU shims for NeDO (import first)
gen/shapes.py      Google Sans glyph -> conforming prism-split tets; four-colour G mark
gen/scenes.py      scene definitions (meshes, kinematic bodies, pins, materials)
gen/run.py         simulation driver -> gen/raw/<scene>.npz (30 fps)
gen/bake.py        -> data/<scene>/scene.json + frames.bin.gz (delta-coded int16)
gen/simdata.py     -> data/<scene>/sim.json (tets, pins, colliders, XPBD parameters)
gen/gpudata.py     -> data/<scene>/nedo.bin.gz (NeDO model arrays) + data/nedo_weights.bin.gz
index.html         three.js player
nedo-gpu.js        NeDO solver in WebGPU (WGSL kernels, DAT, spatial hash, network)
live-nedo.js       "Play with it" driver: real-time stepping, pull spring, stats
live.js            XPBD fallback when WebGPU is unavailable
```
