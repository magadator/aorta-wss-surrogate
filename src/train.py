"""
train.py
--------
End-to-end training entry point:

  1. auto-preprocesses any new/changed *.vtk in data/raw_vtk/ (so adding
     cases and re-running `make train` "just works")
  2. loads all cached cases and splits them (see dataset.py for the rule)
  3. fits GLOBAL normalization stats (log1p(TASS) mean/std) on the TRAIN
     split only, and saves them to results/stats.json -- these same stats
     are reused at inference time by predict.py, so there is no leakage
     and no "the model doesn't know its own output scale" problem.
  4. trains TassSurrogateNet with early stopping on validation loss
  5. evaluates on the held-out test split (if any) in physical units

Usage:
  python src/train.py --epochs 150 --hidden_dim 64 --n_layers 4
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.optim as optim

from preprocess import preprocess_all
from dataset import load_all_cases, make_splits
from model import TassSurrogateNet, total_loss

VELOCITY_SCALE = 1.5   # physically-motivated normalization: divide by expected max inlet velocity
CONSTRICTION_SCALE = 100.0  # constriction is already a percent -> 0..1


def make_cond(velocity, constriction_pct, device):
    return torch.tensor(
        [velocity / VELOCITY_SCALE, constriction_pct / CONSTRICTION_SCALE],
        dtype=torch.float32, device=device,
    )


def fit_target_stats(train_cases):
    all_log = torch.cat([torch.log1p(c["tass"]) for c in train_cases])
    mean = all_log.mean().item()
    std = all_log.std().item() + 1e-8
    return {"log_tass_mean": mean, "log_tass_std": std}


def normalize_target(tass, stats):
    return (torch.log1p(tass) - stats["log_tass_mean"]) / stats["log_tass_std"]


def denormalize_target(pred_norm, stats):
    log_tass = pred_norm * stats["log_tass_std"] + stats["log_tass_mean"]
    tass = torch.expm1(log_tass).clamp(min=0)
    # Retransformation-bias correction (Duan's smearing estimator): point
    # estimates converted back from log-space via expm1 are systematically
    # biased low, worst on the sparse high-TASS tail. "smear_factor" is
    # computed post-hoc on the validation split by compute_smearing.py and
    # is a no-op (1.0) until that script has been run once.
    smear = stats.get("smear_factor", 1.0)
    return tass * smear


def warmup_cosine(optimizer, epoch, warmup_epochs, total_epochs, lr_min, lr_max):
    if epoch < warmup_epochs:
        lr = lr_max * (epoch + 1) / max(1, warmup_epochs)
    else:
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * progress))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


def relative_l2(pred, target):
    num = ((pred - target) ** 2).sum().sqrt()
    den = (target ** 2).sum().sqrt() + 1e-8
    return (num / den).item()


def run_case(model, case, stats, device, lambda_smooth, train=False, optimizer=None):
    x = case["x"].to(device)
    edge_index = case["edge_index"].to(device)
    faces = case["faces"].to(device)
    cell_edge_index = case["cell_edge_index"].to(device)
    tass = case["tass"].to(device)
    cond = make_cond(case["velocity"], case["constriction_pct"], device)
    y = normalize_target(tass, stats).unsqueeze(1)

    if train:
        model.train()
        optimizer.zero_grad()
        pred = model(x, edge_index, faces, cond)
        loss, mse, smooth = total_loss(pred, y, cell_edge_index, lambda_smooth)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        return loss.item()
    else:
        model.eval()
        with torch.no_grad():
            pred = model(x, edge_index, faces, cond)
            loss, mse, smooth = total_loss(pred, y, cell_edge_index, lambda_smooth)
            pred_phys = denormalize_target(pred.squeeze(1), stats)
            rel_l2_phys = relative_l2(pred_phys, tass)
        return loss.item(), rel_l2_phys


def evaluate_cases(model, cases, stats, device, lambda_smooth):
    if not cases:
        return None, None
    losses, rel_l2s = [], []
    for case in cases:
        loss, rl2 = run_case(model, case, stats, device, lambda_smooth, train=False)
        losses.append(loss)
        rel_l2s.append(rl2)
    return sum(losses) / len(losses), sum(rel_l2s) / len(rel_l2s)


def main():
    ap = argparse.ArgumentParser(description="Train the TASS surrogate GNN")
    ap.add_argument("--raw_dir", default="data/raw_vtk")
    ap.add_argument("--proc_dir", default="data/processed")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr_min", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--hidden_dim", type=int, default=64)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lambda_smooth", type=float, default=0.05)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--test_frac", type=float, default=0.20)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Scanning and preprocessing data/raw_vtk/ ...")
    preprocess_all(args.raw_dir, args.proc_dir)

    cases = load_all_cases(args.proc_dir)
    print(f"\nLoaded {len(cases)} case(s): "
          + ", ".join(c["name"] for c in cases))

    train_cases, val_cases, test_cases = make_splits(
        cases, val_frac=args.val_frac, test_frac=args.test_frac, seed=42)
    print(f"Split sizes: train={len(train_cases)} val={len(val_cases)} test={len(test_cases)}")
    if not val_cases:
        print("NOTE: no validation cases -- model selection will use training "
              "loss instead of a held-out set. Add more data for a real val split.")

    stats = fit_target_stats(train_cases)
    with open(results_dir / "stats.json", "w") as f:
        json.dump({
            **stats,
            "velocity_scale": VELOCITY_SCALE,
            "constriction_scale": CONSTRICTION_SCALE,
        }, f, indent=2)

    model = TassSurrogateNet(
        hidden_dim=args.hidden_dim, n_layers=args.n_layers,
        heads=args.heads, dropout=args.dropout,
    ).to(device)
    print(f"Model parameters: {model.count_parameters():,}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_metric = float("inf")
    patience_counter = 0
    history = []
    ckpt_path = results_dir / "best_model.pt"

    print(f"\nTraining for up to {args.epochs} epochs (patience={args.patience})...")
    print(f"{'Epoch':>6} | {'Train':>8} | {'Val':>8} | {'ValRelL2':>9} | {'LR':>8} | {'Time':>6}")
    print("-" * 65)

    for epoch in range(args.epochs):
        t0 = time.time()
        lr = warmup_cosine(optimizer, epoch, args.warmup, args.epochs, args.lr_min, args.lr)

        train_losses = []
        for case in train_cases:
            l = run_case(model, case, stats, device, args.lambda_smooth,
                         train=True, optimizer=optimizer)
            train_losses.append(l)
        train_loss = sum(train_losses) / len(train_losses)

        val_loss, val_rel_l2 = evaluate_cases(model, val_cases, stats, device, args.lambda_smooth)
        selection_metric = val_loss if val_loss is not None else train_loss
        elapsed = time.time() - t0

        history.append({
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6) if val_loss is not None else None,
            "val_rel_l2": round(val_rel_l2, 6) if val_rel_l2 is not None else None,
            "lr": round(lr, 8),
        })

        if (epoch + 1) % max(1, args.epochs // 30) == 0 or epoch == 0:
            vloss_s = f"{val_loss:.4f}" if val_loss is not None else "  n/a "
            vrl2_s = f"{val_rel_l2*100:.1f}%" if val_rel_l2 is not None else "  n/a "
            print(f"{epoch+1:>6} | {train_loss:>8.4f} | {vloss_s:>8} | "
                  f"{vrl2_s:>9} | {lr:>8.2e} | {elapsed:>5.1f}s")

        if selection_metric < best_metric:
            best_metric = selection_metric
            patience_counter = 0
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "selection_metric": best_metric,
                "stats": stats,
                "args": vars(args),
            }, ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping at epoch {epoch+1} (patience={args.patience})")
                break

    # Also save the LAST-epoch weights (regardless of val-loss selection) as
    # a separate checkpoint. best_model.pt is chosen by lowest val loss,
    # which with very few training geometries can pick an almost-untrained
    # early epoch if val loss rises almost immediately (overfitting to a
    # handful of shapes) -- last_model.pt lets you check with
    # `evaluate.py --checkpoint results/last_model.pt --split train` whether
    # a fully-trained model fits its own training geometries well even if it
    # doesn't generalize, which best_model.pt alone can't tell you.
    last_ckpt_path = results_dir / "last_model.pt"
    torch.save({
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "selection_metric": selection_metric,
        "stats": stats,
        "args": vars(args),
    }, last_ckpt_path)

    ckpt = torch.load(ckpt_path, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    test_loss, test_rel_l2 = evaluate_cases(model, test_cases, stats, device, args.lambda_smooth)

    print(f"\n{'='*65}")
    print(f"Best selection metric: {best_metric:.4f} (epoch {ckpt['epoch']})")
    if test_loss is not None:
        print(f"Test loss:    {test_loss:.4f}")
        print(f"Test rel-L2:  {test_rel_l2:.4f}  ({test_rel_l2*100:.1f}%)")
    else:
        print("No test cases in this split -- add more geometries for a "
              "held-out test evaluation.")
    print(f"{'='*65}")

    metrics = {
        "best_selection_metric": best_metric,
        "best_epoch": ckpt["epoch"],
        "test_loss": test_loss,
        "test_rel_l2": test_rel_l2,
        "n_params": model.count_parameters(),
        "split": {
            "train": [c["name"] for c in train_cases],
            "val": [c["name"] for c in val_cases],
            "test": [c["name"] for c in test_cases],
        },
        "args": vars(args),
    }
    with open(results_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(results_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nResults saved to {results_dir}/  (checkpoint: {ckpt_path}, "
          f"last-epoch checkpoint: {last_ckpt_path})")
    print("\nTraining and testing done. To predict TASS on a new geometry, run:")
    print("  ./surrogate mygeo.vtk 1.2 70")
    print("  (positional args: geometry.vtk  velocity  constriction_pct)")


if __name__ == "__main__":
    main()
