"""
predict.py
----------
Run inference: given a NEW geometry VTK file (points + triangle POLYGONS --
CELL_DATA is not required, and is ignored if present) plus a velocity and a
constriction percentage, predict per-cell TASS and write a VTK in the same
POLYDATA format as the TASS training files, with a CELL_DATA "TASS" scalar
added.

Usage (via the `surrogate` wrapper script from the repo root):
  ./surrogate mygeo.vtk 1.2 70
  ./surrogate mygeo.vtk 1.2 70 --out mygeo_predicted.vtk
  ./surrogate mygeo.vtk 1.2 70 --checkpoint results/best_model.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from vtk_io import read_vtk_polydata, write_vtk_polydata
from mesh_features import compute_vertex_normals, build_node_edge_index
from model import TassSurrogateNet
from train import make_cond, denormalize_target


def main():
    ap = argparse.ArgumentParser(
        description="Predict TASS on a new geometry given velocity and constriction %%")
    ap.add_argument("geometry", help="path to a geometry .vtk (POLYDATA, points + POLYGONS)")
    ap.add_argument("velocity", type=float, help="inlet velocity, e.g. 1.2")
    ap.add_argument("constriction_pct", type=float, help="false-lumen constriction %%, e.g. 70")
    ap.add_argument("--checkpoint", default="results/best_model.pt")
    ap.add_argument("--no_smear", action="store_true",
                     help="skip the post-hoc smear_factor correction from "
                          "compute_smearing.py, even if the checkpoint has "
                          "one saved. Useful for A/B-checking whether the "
                          "correction is actually helping on a given case.")
    ap.add_argument("--out", default=None,
                     help="output .vtk path (default: <geometry>_predicted.vtk)")
    args = ap.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No trained model found at {ckpt_path}. Run `make train` first "
            f"(or `python src/train.py`).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved_args = ckpt["args"]
    stats = ckpt["stats"]

    model = TassSurrogateNet(
        hidden_dim=saved_args["hidden_dim"], n_layers=saved_args["n_layers"],
        heads=saved_args["heads"], dropout=saved_args["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    geom_path = Path(args.geometry)
    poly = read_vtk_polydata(geom_path)
    points = poly.points.astype(np.float32)
    faces = poly.polygons.astype(np.int64)
    print(f"Loaded geometry {geom_path.name}: {poly.n_points} points, {poly.n_cells} cells")

    pos_min = points.min(axis=0)
    pos_max = points.max(axis=0)
    scale = float(np.linalg.norm(pos_max - pos_min)) + 1e-8
    pos_norm = (points - pos_min) / scale
    normals = compute_vertex_normals(points, faces)
    x = np.concatenate([pos_norm, normals], axis=1).astype(np.float32)
    edge_index = build_node_edge_index(faces)

    x_t = torch.from_numpy(x).to(device)
    edge_index_t = torch.from_numpy(edge_index).to(device)
    faces_t = torch.from_numpy(faces).to(device)
    cond = make_cond(args.velocity, args.constriction_pct, device)

    print(f"Predicting TASS for velocity={args.velocity}, "
          f"constriction={args.constriction_pct}% ...")
    with torch.no_grad():
        pred_norm = model(x_t, edge_index_t, faces_t, cond).squeeze(1)
        pred_tass = denormalize_target(
            pred_norm,
            {**stats, "smear_factor": 1.0} if args.no_smear else stats,
        ).cpu().numpy()

    out_path = Path(args.out) if args.out else geom_path.with_name(
        geom_path.stem + "_predicted.vtk")
    write_vtk_polydata(
        out_path, points=points, polygons=faces,
        cell_scalars={"TASS": pred_tass},
        header=f"TASS surrogate prediction: vel={args.velocity} constriction={args.constriction_pct}%",
    )

    print(f"TASS range: [{pred_tass.min():.4e}, {pred_tass.max():.4e}], "
          f"mean {pred_tass.mean():.4e}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
