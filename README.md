# NeDO Playground

Interactive zero-copy **WebGPU** cloth and squishy soft-body playground powered by **NeDO** (*Neural Deformable Optimizer* — Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, Anka He Chen, 2026; [project page](https://zhoujingyu.com/nedo/), [code](https://github.com/zhojyu/nedo), Apache-2.0).

**Live Demo:** https://zlyfunction.github.io/nedo-playground/

## Scenes

| Scene | Description | Mesh |
|---|---|---|
| `google_toys` | **Google Squishy Toys** — Stan the T-Rex, Antigravity, Gemini, and Nano Banana dropping and bouncing live on WebGPU | 1,816 verts · 6,273 tets |
| `cloth_spin` | **Four-colour silk twirl** — four silk layers in Google colours drape over a spinning ball on a stand | 4,356 verts · 8,192 tris |
| `curtain_reveal` | **Curtain call** — two velvet panels slide open on a rail, gathering into pleats to reveal the Google G | 3,128 verts · 5,940 tris |
| `jelly_google` | **Jelly Google** — six Google Sans tetrahedral letters drop, squash, and wobble | 2,528 verts · 8,424 tets |

## WebGPU Engine Architecture

- **FP16 Neural Optimizer (`nedo-gpu.js`)**: Runs the released 114K-parameter 9-D GNN checkpoint in `shader-f16` (with automatic `f32` fallback) using `16×4` low-register tiled dense kernels, `32×4` coalesced CSR neighbor aggregation, and single-workgroup RMS finalize & scale controller.
- **Element-Parallel Elasticity**: Evaluates cloth stretching/dihedral bending and Stable Neo-Hookean tetrahedra once per element before gathering per vertex.
- **Dynamic 3-Level Clustered BVH**: Morton-sorted 64-primitive clusters refit on GPU in a single dispatch with 4-lane cooperative VT/EE queries and swept-AABB DAT truncation for penetration-free contact.
- **Zero-Copy WebGPU Renderer (`nedo-render.js`)**: Shares the same `GPUDevice` and `GPUQueue` as the solver — GPU-computed vertex normals, 9-tap PCF shadow map, 4× MSAA PBR shading, and live GPU tether rendering with zero per-frame CPU position readback.
- **Decoupled Async GPU Pump (`live-nedo.js`)**: Pipelined submits (`onSubmittedWorkDone`) with adaptive ~9 ms split-step iteration budgets so both desktop and mobile/iPad GPUs stay responsive. Falls back to Three.js + XPBD (`live.js`) when WebGPU is unavailable (or with `?xpbd`).

## Running Locally

Serve the repository root with any static HTTP server:

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000/` in a WebGPU-capable browser (Chrome, Edge, or Safari).

## Files

```
index.html         Interactive UI, smooth camera, scene loader
nedo-gpu.js        NeDO WebGPU compute solver (FP16 GNN, element elasticity, BVH, DAT)
nedo-render.js     Zero-copy native WebGPU PBR renderer & GPU normal pipeline
live-nedo.js       Async pipelined GPU pump, ray picking, and Gaussian pull spring
live.js            XPBD fallback solver when WebGPU is unavailable
data/              Scene meshes, baked clips, NeDO model packs, and 114K weights
gen/               Offline scene & toy mesh generators (make_toys.py, scenes.py, gpudata.py)
```
