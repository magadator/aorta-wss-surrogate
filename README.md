# Aorta TASS Surrogate — GNN-Based Wall Shear Stress Prediction

A **Graph Neural Network (GNN) surrogate model** that predicts the
spatially-resolved **TASS field** (time-averaged wall shear stress
magnitude, TASS = √(ssx_avg² + ssy_avg² + ssz_avg²)) on aortic dissection
surface meshes, conditioned on two flow parameters: **inlet velocity** and
**false-lumen constriction %**.

Given a new geometry (a POLYDATA VTK you haven't run TASS on), the trained
model predicts the TASS field directly — no solver run required:

```
./surrogate mygeo.vtk 1.2 70
```

---

## How this fits your data

Your TASS exports follow this naming convention, and the pipeline parses it
automatically:

```
{constriction}_vel{velocity}_{geometry}.vtk

constriction : no_constriction | constriction_30pct | constriction_60pct | constriction_90pct
velocity     : 0.5 | 1 | 1.5   (inlet velocity)
geometry     : 1..7            (distinct vessel shape)
```

Examples: `no_constriction_vel1_1.vtk`, `constriction_30pct_vel1.5_7.vtk`.

**Just drop files into `data/raw_vtk/` and run `make train`.** Every run
rescans that directory, and only new/changed `.vtk` files are reprocessed
(mtime-based cache) — you never need to touch the code as you go from 2
cases to 14 to 84.

---

## Architecture

```
Surface mesh (N nodes, F triangles)
        |
 [pos_norm(3), normal(3)]           geometry-only features, no flow info
        |
   Node Encoder (MLP)
        |
   GATv2 Block x 4                   message passing over mesh connectivity
        |
   node embeddings
        |
   mean-pool 3 nodes per triangle -> per-cell embedding
        |
   concat [cell_embedding, velocity_norm, constriction_frac]
        |
   Cell Decoder (MLP)  ->  predicted TASS per triangle
```

The geometry encoder only ever sees shape (position + surface normal) —
the flow condition (velocity, constriction %) is injected right before the
final regression head. This keeps the two signals separate: the expensive
GAT layers learn "what does this vessel look like," and the cheap 2-scalar
flow condition is combined in at the very end. With a handful of training
geometries this is a much better-conditioned learning problem than mixing
flow condition into every node from the start.

A **cell-adjacency smoothness loss** (triangles sharing a mesh edge should
have similar TASS) acts as a soft physical prior, consistent with the
boundary-layer continuity of a real shear-stress field.

---

## Project structure

```
aorta-wss-surrogate/
├── Makefile
├── requirements.txt
├── surrogate                  # ./surrogate mygeo.vtk <vel> <constriction_pct>
│
├── data/
│   ├── raw_vtk/                # <- put your TASS *.vtk files here
│   └── processed/               # cached graph tensors (auto-built, gitignore-able)
│
├── src/
│   ├── vtk_io.py                 # dependency-free legacy ASCII VTK POLYDATA reader/writer
│   ├── case_index.py              # filename convention parsing + directory scan
│   ├── mesh_features.py            # vectorized normals / mesh graph / cell adjacency
│   ├── preprocess.py                # raw vtk -> cached graph .pt (auto, mtime-cached)
│   ├── dataset.py                    # loading + geometry-aware train/val/test split
│   ├── model.py                       # TassSurrogateNet (GATv2 + physics smoothness loss)
│   ├── train.py                        # training entry point (calls preprocess itself)
│   ├── evaluate.py                      # re-run test split from a saved checkpoint
│   └── predict.py                        # inference on a brand-new geometry
│
└── results/
    ├── best_model.pt            # checkpoint (weights + args + normalization stats)
    ├── stats.json                # normalization stats fit on the TRAIN split only
    ├── metrics.json               # summary metrics + train/val/test case names
    ├── history.json                # per-epoch loss curve
    ├── test_metrics.json            # per-case test metrics (rel-L2, MAE, RMSE, R²)
    └── predictions/                  # saved test-set predictions (.npz, optionally .vtk)
```

---

## Quick start

```bash
make install     # torch + torch_geometric + numpy
make check        # verify the environment

# Put your TASS *.vtk files in data/raw_vtk/, named per the convention above,
# then:
make train          # auto-preprocesses new files, trains, prints a split summary
make evaluate         # test-set metrics (only if there's a held-out test split)

./surrogate mygeo.vtk 1.2 70    # predict TASS on a new geometry
```

`make train` prints exactly this at the end, so you always know the next
command:

```
Training and testing done. To predict TASS on a new geometry, run:
  ./surrogate mygeo.vtk 1.2 70
  (positional args: geometry.vtk  velocity  constriction_pct)
```

---

## Train / test splitting — the rule, and why

Each **geometry** (1..7, ...) is a distinct vessel shape. Different
velocity/constriction cases on the *same* geometry share the same mesh and
are highly correlated. If a geometry shows up in both train and test (just
at a different flow condition), the reported test error mostly measures
interpolation across flow conditions on an *already-seen* shape — not
generalization to a genuinely new one, which is the actual point of a
surrogate model.

So `dataset.py` splits at the **geometry** level whenever there's enough
data to do it:

| Distinct geometries | Rule |
|---|---|
| ≥ 3 | hold out ~20% of geometries (≥1) for test, ~15% (≥1) for val, rest for train — **whole geometries only** |
| 2 | 1 geometry for train, 1 for test, no val split |
| 1 (your current data) | geometry-level splitting is impossible; falls back to a **random split by case**, with a printed warning that this only tests interpolation across velocity/constriction on a seen shape |

This is automatic and re-evaluates every run — as you go from 1 geometry to
7, training will quietly switch to the stricter geometry-held-out test
without you changing anything.

**Be aware right now:** with only 2 cases (both geometry "1"), there isn't
enough data for the model to learn anything generalizable, and there's no
real test set. This is expected — the pipeline is validated and ready, but
the *model* will only start meaning something once more geometries are in
`data/raw_vtk/`. I'd treat anything trained on fewer than ~3 geometries as
a plumbing check, not a result.

---

## Key files if you want to tune something

| File | What to change |
|---|---|
| `src/train.py` | `--hidden_dim`, `--n_layers`, `--heads`, `--lr`, `--epochs`, `--patience`, `--lambda_smooth` (physics smoothness weight) |
| `src/dataset.py` | `val_frac` / `test_frac` (also settable via `train.py --val_frac/--test_frac`) |
| `src/model.py` | `TassSurrogateNet` architecture, `cell_smoothness_loss` |
| `src/case_index.py` | filename regex, if the naming convention ever changes |

Override Makefile defaults on the command line, e.g.:

```bash
make train EPOCHS=500 HIDDEN_DIM=128 N_LAYERS=6
```

---

## Notes on the VTK I/O

`src/vtk_io.py` is a small, dependency-free reader/writer for legacy ASCII
VTK POLYDATA (no `vtk`/`pyvista` package needed anywhere in this repo).
It reads POINTS, POLYGONS, and CELL_DATA/POINT_DATA SCALARS blocks, and
writes files in the same format TASS produces — verified to round-trip
exactly against your real TASS exports (points, triangles, and TASS values
all match bit-for-bit after a write→read cycle).

Non-triangular polygons are fan-triangulated defensively on read, though
all TASS exports observed so far are pure triangle meshes.

---

## Author

**Gokul G. Anugrah, Ph.D.**
Computational Fluid Dynamics | DNS Solver Development | Cardiovascular Hemodynamics
University of Kentucky — IBM-based DNS for aortic dissection geometries
