"""
compute_smearing.py
--------------------
Computes a Duan's-smearing-style bias correction for the log1p/expm1
retransformation used by denormalize_target(), using the VALIDATION split
(never test -- this must stay untouched for honest reporting).

Why this is needed: MSE is minimized in normalized log-space, but predictions
are converted back to physical units via expm1(pred). Because expm1 is
convex, transforming a point estimate back from log-space systematically
UNDER-estimates the true expected value in raw units, and the bias grows
with how much residual error the model has at that point -- worst in the
sparse high-TASS tail (exactly the peak-WSS cells that matter clinically).

This script computes a single scalar correction factor:

    smear_factor = median( true_tass / pred_tass_raw )

over all validation cells, and writes it into the checkpoint's stats dict
as "smear_factor". denormalize_target() then multiplies by this factor.
This does NOT require retraining -- it's a one-time post-hoc calibration
pass over the existing checkpoint.

Usage:
    python src/compute_smearing.py --checkpoint results/best_model.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from dataset import load_all_cases, make_splits
from model import TassSurrogateNet
from train import make_cond, denormalize_target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="results/best_model.pt")
    ap.add_argument("--proc_dir", default="data/processed")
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

    cases = load_all_cases(args.proc_dir)
    train_cases, val_cases, test_cases = make_splits(cases)
    calib_cases = val_cases if val_cases else train_cases
    if not val_cases:
        print("WARNING: no val split available -- calibrating on train cases "
              "instead. This will underestimate the bias correction; add "
              "more geometries so a real val split exists.")

    ratios = []
    with torch.no_grad():
        for case in calib_cases:
            x = case["x"].to(device)
            edge_index = case["edge_index"].to(device)
            faces = case["faces"].to(device)
            true_tass = case["tass"].to(device)
            cond = make_cond(case["velocity"], case["constriction_pct"], device)

            pred_norm = model(x, edge_index, faces, cond).squeeze(1)
            pred_tass_raw = denormalize_target(pred_norm, stats)  # uncorrected

            # avoid div-by-zero on near-zero cells
            mask = pred_tass_raw > 1e-6
            r = (true_tass[mask] / pred_tass_raw[mask]).cpu().numpy()
            ratios.append(r)

    ratios = np.concatenate(ratios)
    # robust central tendency -- median is less swayed by any single
    # outlier cell than the mean would be
    smear_factor = float(np.median(ratios))
    print(f"Computed smear_factor = {smear_factor:.4f} "
          f"over {len(ratios)} validation cells "
          f"(mean ratio = {ratios.mean():.4f}, "
          f"90th pct = {np.percentile(ratios, 90):.4f})")

    stats["smear_factor"] = smear_factor
    ckpt["stats"] = stats
    torch.save(ckpt, args.checkpoint)
    print(f"Wrote smear_factor into {args.checkpoint} stats. "
          f"predict.py/evaluate.py will pick it up automatically "
          f"once denormalize_target() is updated (see patch).")


if __name__ == "__main__":
    main()
