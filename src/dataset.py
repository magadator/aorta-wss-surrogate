"""
dataset.py
----------
Loads cached case graphs (data/processed/*.pt) and splits them into
train/val/test.

Splitting rule -- why split by GEOMETRY, not by case:
  Each "geometry" (1..7, ...) is a distinct patient/vessel shape. Different
  velocity/constriction cases on the *same* geometry share the same mesh
  and are highly correlated -- if the same geometry shows up in both train
  and test (just at a different flow rate), the reported test error mostly
  measures interpolation across flow conditions on an already-seen shape,
  not generalization to a new shape. Since the eventual goal is to predict
  TASS on a brand-new geometry, splits are made at the geometry level
  whenever there are enough distinct geometries to do so:

    - >= 3 distinct geometries: hold out ~20% of geometries (>=1) for test,
      ~15% (>=1) for val, remaining for train -- all whole geometries.
    - exactly 2 distinct geometries: 1 geometry for train, 1 for test,
      no val split (too little data to hold out a third slice).
    - 1 distinct geometry (current dataset): geometry-level splitting is
      impossible, so we fall back to a random split *by case*. This only
      tests interpolation across velocity/constriction on a seen shape --
      not geometry generalization -- and a warning is printed to make that
      limitation explicit.

  As more geometries are added, re-running training automatically switches
  over to the stricter geometry-level split.
"""

from __future__ import annotations
import random
from pathlib import Path

import torch


def load_all_cases(proc_dir="data/processed") -> list[dict]:
    proc_dir = Path(proc_dir)
    files = sorted(proc_dir.glob("*.pt"))
    if not files:
        raise FileNotFoundError(
            f"No processed cases in {proc_dir}. Run preprocess.py first."
        )
    return [torch.load(f, weights_only=False) for f in files]


def make_splits(cases: list[dict], val_frac=0.15, test_frac=0.20, seed=42):
    """Returns (train_cases, val_cases, test_cases)."""
    rng = random.Random(seed)
    geoms = sorted({c["geometry"] for c in cases})
    n_geom = len(geoms)

    if n_geom >= 3:
        shuffled = geoms[:]
        rng.shuffle(shuffled)
        n_test = max(1, round(n_geom * test_frac))
        n_val = max(1, round(n_geom * val_frac)) if n_geom - n_test >= 2 else 0
        n_test = min(n_test, n_geom - 1)
        n_val = min(n_val, n_geom - n_test - 1) if n_geom - n_test - 1 > 0 else 0

        test_g = set(shuffled[:n_test])
        val_g = set(shuffled[n_test:n_test + n_val])
        train_g = set(shuffled[n_test + n_val:])

        train = [c for c in cases if c["geometry"] in train_g]
        val = [c for c in cases if c["geometry"] in val_g]
        test = [c for c in cases if c["geometry"] in test_g]
        print(f"Split by geometry: train_geoms={sorted(train_g)} "
              f"val_geoms={sorted(val_g)} test_geoms={sorted(test_g)}")

    elif n_geom == 2:
        shuffled = geoms[:]
        rng.shuffle(shuffled)
        train_g, test_g = {shuffled[0]}, {shuffled[1]}
        train = [c for c in cases if c["geometry"] in train_g]
        val = []
        test = [c for c in cases if c["geometry"] in test_g]
        print(f"Split by geometry (only 2 geometries available, no val split): "
              f"train_geom={sorted(train_g)} test_geom={sorted(test_g)}")

    else:
        print("WARNING: only 1 distinct geometry in the dataset -- cannot "
              "hold out an unseen shape. Falling back to a random split by "
              "case. Test metrics below only measure interpolation across "
              "velocity/constriction on an already-seen geometry, not "
              "generalization to a new one. Add more geometries (2, 3, ...) "
              "to get a real held-out-shape test.")
        idx = list(range(len(cases)))
        rng.shuffle(idx)
        n = len(idx)
        if n < 3:
            train, val, test = [cases[i] for i in idx], [], []
        else:
            n_test = max(1, round(n * test_frac))
            n_val = max(1, round(n * val_frac)) if n - n_test >= 2 else 0
            test = [cases[i] for i in idx[:n_test]]
            val = [cases[i] for i in idx[n_test:n_test + n_val]]
            train = [cases[i] for i in idx[n_test + n_val:]]

    if not train:
        raise ValueError("Split produced an empty training set -- add more data.")
    return train, val, test
