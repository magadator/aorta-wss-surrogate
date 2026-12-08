"""
evaluate.py
-----------
Reload a trained checkpoint and re-run the test split, saving per-case
metrics and a predicted-vs-true VTK for each test case (handy for opening
side-by-side in ParaView).

Usage:
  python src/evaluate.py --checkpoint results/best_model.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dataset import load_all_cases, make_splits
from model import TassSurrogateNet
from train import make_cond, denormalize_target, relative_l2
from vtk_io import write_vtk_polydata


def patient_metrics(pred, true):
    pred = np.asarray(pred)
    true = np.asarray(true)
    rel_l2 = np.sqrt(((pred - true) ** 2).sum()) / (np.sqrt((true ** 2).sum()) + 1e-8)
    mae = np.abs(pred - true).mean()
    rmse = np.sqrt(((pred - true) ** 2).mean())
    ss_res = ((pred - true) ** 2).sum()
    ss_tot = ((true - true.mean()) ** 2).sum() + 1e-8
    r2 = 1 - ss_res / ss_tot
    return {"rel_l2": float(rel_l2), "mae": float(mae), "rmse": float(rmse), "r2": float(r2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="results/best_model.pt")
    ap.add_argument("--proc_dir", default="data/processed")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--save_vtk", action="store_true",
                     help="also write predicted-TASS VTKs for test cases")
    ap.add_argument("--split", choices=["train", "val", "test"], default="test",
                     help="which split to evaluate on. Default 'test' (the "
                          "normal held-out-geometry report). Use 'train' as "
                          "a sanity check -- if the model can't fit its own "
                          "training geometries either, the problem is "
                          "underfitting/undertraining, not just failure to "
                          "generalize to new shapes.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved_args = ckpt["args"]
    stats = ckpt["stats"]

    model = TassSurrogateNet(
        hidden_dim=saved_args["hidden_dim"], n_layers=saved_args["n_layers"],
        heads=saved_args["heads"], dropout=saved_args["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint from epoch {ckpt['epoch']}")

    cases = load_all_cases(args.proc_dir)
    train_cases, val_cases, test_cases = make_splits(
        cases, val_frac=saved_args["val_frac"], test_frac=saved_args["test_frac"],
        seed=42
    eval_cases = {"train": train_cases, "val": val_cases, "test": test_cases}[args.split]

    if not eval_cases:
        print(f"No {args.split} cases in this split -- nothing to evaluate.")
        return

    results_dir = Path(args.results_dir)
    pred_dir = results_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = []
    print(f"\nEvaluating {len(eval_cases)} {args.split} case(s)...")
    print(f"{'Case':>30} | {'Rel-L2':>8} | {'MAE':>10} | {'RMSE':>10} | {'R2':>8}")
    print("-" * 78)

    for case in eval_cases:
        x = case["x"].to(device)
        edge_index = case["edge_index"].to(device)
        faces = case["faces"].to(device)
        cond = make_cond(case["velocity"], case["constriction_pct"], device)

        with torch.no_grad():
            pred_norm = model(x, edge_index, faces, cond).squeeze(1)
            pred_tass = denormalize_target(pred_norm, stats).cpu().numpy()

        true_tass = case["tass"].numpy()
        m = patient_metrics(pred_tass, true_tass)
        m["case"] = case["name"]
        all_metrics.append(m)
        print(f"{case['name']:>30} | {m['rel_l2']:>8.4f} | {m['mae']:>10.3e} | "
              f"{m['rmse']:>10.3e} | {m['r2']:>8.4f}")

        np.savez_compressed(pred_dir / f"{case['name']}_pred.npz",
                             tass_pred=pred_tass, tass_true=true_tass)

        if args.save_vtk:
            out_path = pred_dir / f"{case['name']}_pred.vtk"
            write_vtk_polydata(
                out_path,
                points=case["points"].numpy(),
                polygons=case["faces"].numpy(),
                cell_scalars={"TASS_pred": pred_tass, "TASS_true": true_tass},
            )

    rel_l2s = [m["rel_l2"] for m in all_metrics]
    r2s = [m["r2"] for m in all_metrics]
    print(f"\nMean relative L2 error: {np.mean(rel_l2s):.4f} ({np.mean(rel_l2s)*100:.1f}%)")
    print(f"Mean R2:                {np.mean(r2s):.4f}")

    with open(results_dir / f"{args.split}_metrics.json", "w") as f:
        json.dump({"per_case": all_metrics,
                    "mean_rel_l2": float(np.mean(rel_l2s)),
                    "mean_r2": float(np.mean(r2s))}, f, indent=2)
    print(f"\nMetrics saved to {results_dir}/{args.split}_metrics.json")
    print(f"Predictions saved to {pred_dir}/")


if __name__ == "__main__":
    main()
