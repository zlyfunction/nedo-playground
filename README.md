# NeDO Playground

Cloth and soft-body scenes solved by **NeDO**, the *Neural Deformable Optimizer*
(Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, Anka He Chen, 2026;
[project page](https://zhoujingyu.com/nedo/), [code](https://github.com/zhojyu/nedo), Apache-2.0).
NeDO replaces the Newton or Gauss–Seidel inner loop of an implicit-Euler cloth solver with a
110K-parameter graph network that iteratively minimises the incremental potential.

Each scene is simulated offline with the released checkpoint and baked into a compact clip.
`index.html` replays it with three.js. Nothing runs server-side.

**Play with it** (live mode) picks up whatever frame is on screen and keeps simulating it in the
browser with a small XPBD solver (`live.js`), so you can drag the cloth or fling the letters.
That part is a real-time approximation, not NeDO:

- cloth: inextensible stretch edges that are soft under compression, dihedral-pair bending,
  long-range tethers to the curtain rings, vertex–triangle contacts between sheets (each contact
  keeps the side it was first seen on, so a sheet that slips through is pushed back), friction
- jelly: tet edge and volume constraints plus per-letter shape matching for body-scale stiffness;
  interior vertices (not in the bake) are placed by a rigid fit and relaxed against the surface
- the baked frame is not at rest, so rest lengths blend in from what is on screen over ~0.6 s
- substeps adapt to keep the frame budget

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
python simdata.py                                  # -> data/*/sim.json for live mode
```

`--quick` runs a coarse, short version of a scene for iteration.

## Files

```
gen/cpu_patch.py   CPU shims for NeDO (import first)
gen/shapes.py      Google Sans glyph -> conforming prism-split tets; four-colour G mark
gen/scenes.py      scene definitions (meshes, kinematic bodies, pins, materials)
gen/run.py         simulation driver -> gen/raw/<scene>.npz (30 fps)
gen/bake.py        -> data/<scene>/scene.json + frames.bin.gz (delta-coded int16)
gen/simdata.py     -> data/<scene>/sim.json (tets, pins, colliders, live-solver parameters)
index.html         three.js player
live.js            real-time XPBD solver behind "Play with it"
```
