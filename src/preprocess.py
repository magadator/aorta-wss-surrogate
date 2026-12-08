"""
preprocess.py
-------------
Converts raw TASS VTK files (data/raw_vtk/*.vtk) into cached per-case graph
tensors (data/processed/*.pt), one file per case. Re-run any time -- only
cases that are new or whose source .vtk changed (mtime-based) are rebuilt,
so this is safe and fast to call automatically from train.py every run.

Each cached case is a plain dict (not a PyG Data, to avoid coupling this
step to torch_geometric's exact version) containing:

    x            : (N, 6) float32   node features [pos_norm(3), normal(3)]
    edge_index   : (2, 2E) int64    mesh node graph (bidirectional)
    faces        : (F, 3) int64     triangle connectivity (local node ids)
    cell_edge_index : (2, 2A) int64 adjacent-triangle pairs (bidirectional)
    tass         : (F,) float32     target: TASS per cell (raw, dyn/cm^2 units
                                     as exported by TASS)
    velocity     : float
    constriction_pct : float
    geometry     : int
    name         : str
"""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import torch

from case_index import scan_cases
from vtk_io import read_vtk_polydata
from mesh_features import compute_vertex_normals, build_node_edge_index, build_cell_adjacency


def build_case_graph(case) -> dict:
    poly = read_vtk_polydata(case.path)
    points = poly.points.astype(np.float32)
    faces = poly.polygons.astype(np.int64)

    if "TASS" not in poly.cell_scalars:
        raise ValueError(f"{case.path}: no CELL_DATA 'TASS' scalar found")
    tass = poly.cell_scalars["TASS"].astype(np.float32)

    # Normalize position by this case's own bounding-box diagonal so the
    # geometry encoder sees shape, not absolute scale/position -- this is
    # what lets the same encoder generalize across different geometries.
    pos_min = points.min(axis=0)
    pos_max = points.max(axis=0)
    scale = float(np.linalg.norm(pos_max - pos_min)) + 1e-8
    pos_norm = (points - pos_min) / scale

    normals = compute_vertex_normals(points, faces)

    x = np.concatenate([pos_norm, normals], axis=1).astype(np.float32)  # (N,6)
    edge_index = build_node_edge_index(faces)
    cell_edge_index = build_cell_adjacency(faces)

    return dict(
        points=torch.from_numpy(points),
        x=torch.from_numpy(x),
        edge_index=torch.from_numpy(edge_index),
        faces=torch.from_numpy(faces),
        cell_edge_index=torch.from_numpy(cell_edge_index),
        tass=torch.from_numpy(tass),
        velocity=float(case.velocity),
        constriction_pct=float(case.constriction_pct),
        geometry=int(case.geometry),
        name=case.name,
    )


def preprocess_all(raw_dir="data/raw_vtk", proc_dir="data/processed", force=False):
    raw_dir = Path(raw_dir)
    proc_dir = Path(proc_dir)
    proc_dir.mkdir(parents=True, exist_ok=True)

    cases = scan_cases(raw_dir)
    if not cases:
        raise FileNotFoundError(
            f"No cases found in {raw_dir}. Files must match "
            f"'{{no_constriction|constriction_Npct}}_vel{{V}}_{{geom}}.vtk'."
        )

    built, skipped = [], []
    for case in cases:
        out_path = proc_dir / f"{case.name}.pt"
        if (not force) and out_path.exists() and out_path.stat().st_mtime >= case.path.stat().st_mtime:
            skipped.append(case.name)
            continue
        print(f"  preprocessing {case.name} ...", end=" ", flush=True)
        graph = build_case_graph(case)
        torch.save(graph, out_path)
        print(f"{graph['x'].shape[0]} nodes, {graph['faces'].shape[0]} cells")
        built.append(case.name)

    # Prune cached files for raw vtks that were removed/renamed.
    valid_names = {c.name for c in cases}
    for f in proc_dir.glob("*.pt"):
        if f.stem not in valid_names:
            f.unlink()

    print(f"Preprocess done: {len(built)} built, {len(skipped)} up to date, "
          f"{len(cases)} total cases in {proc_dir}/")
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default="data/raw_vtk")
    ap.add_argument("--proc_dir", default="data/processed")
    ap.add_argument("--force", action="store_true", help="rebuild even if cache looks current")
    args = ap.parse_args()
    preprocess_all(args.raw_dir, args.proc_dir, force=args.force)


if __name__ == "__main__":
    main()
