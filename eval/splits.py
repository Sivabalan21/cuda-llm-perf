#!/usr/bin/env python3
"""Step 9: evaluation splits over data/processed/dataset.csv -> data/splits.json.

Every row is identified by  row_id = "<kernel>|<n>|<block>".  For each split,
splits.json maps row_id -> fold:
  fold k >= 0  the row is TEST data in fold k (and training data in every other fold)
  fold -1      the row is never tested (training data in every fold)
So: test(k) = {fold == k}; train(k) = {fold != k}. Models must also drop rows
whose status is not "ok" from training (see train_mask in eval/metrics.py).

Splits:
  group_kfold   PRIMARY. 5 folds grouped by source program (meta.yaml `group`):
                every size, block size and variant of a program (e.g. reduce0..6,
                vec_div/vec_mul/...) is in the same fold. Groups are assigned
                greedily (largest first, seeded tie order) to the fold with the
                fewest rows, so folds are balanced and reproducible.
  random_kfold  5 folds over rows, ignoring kernels. ONLY to show the leakage gap.
  novel         1 fold: train on public kernels (HeCBench + cuda-samples), test on
                our own kernels (coursework, variants, own_new): contamination probe.
  size_extrap   1 fold: per kernel, the 4 smallest sizes train, the 2 largest test.
                The only split where same-kernel examples (B5, in-kernel few-shot)
                are legal.

Few-shot retrieval for a test row in fold k may only use rows with fold != k.

    python eval/splits.py                 # write data/splits.json (seed 0) and print a summary
    python eval/splits.py --seed 1 --out /tmp/s.json
"""
import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "processed" / "dataset.csv"
SPLITS = ROOT / "data" / "splits.json"
K = 5
PUBLIC_ORIGINS = {"hecbench", "cuda_samples"}


def row_ids(df):
    return [f"{k}|{n}|{b}" for k, n, b in zip(df["kernel"], df["n"], df["block"])]


def group_kfold(df, k=K, seed=0):
    sizes = df.groupby("group").size().to_dict()
    groups = sorted(sizes)
    random.Random(seed).shuffle(groups)
    groups.sort(key=lambda g: -sizes[g])          # stable: equal sizes keep the seeded order
    load, of_group = [0] * k, {}
    for g in groups:
        f = min(range(k), key=lambda i: (load[i], i))
        of_group[g] = f
        load[f] += sizes[g]
    return dict(zip(row_ids(df), (of_group[g] for g in df["group"])))


def random_kfold(df, k=K, seed=0):
    ids = row_ids(df)
    order = list(range(len(ids)))
    random.Random(seed).shuffle(order)
    return {ids[i]: pos % k for pos, i in enumerate(order)}


def novel(df):
    return {r: (-1 if o in PUBLIC_ORIGINS else 0) for r, o in zip(row_ids(df), df["origin"])}


def size_extrap(df, n_test=2):
    largest = df.groupby("kernel")["n"].apply(lambda s: set(sorted(s.unique())[-n_test:])).to_dict()
    return {r: (0 if n in largest[k] else -1) for r, k, n in zip(row_ids(df), df["kernel"], df["n"])}


def make_splits(df, seed=0):
    return {
        "group_kfold": group_kfold(df, K, seed),
        "random_kfold": random_kfold(df, K, seed),
        "novel": novel(df),
        "size_extrap": size_extrap(df),
    }


def load(path=SPLITS):
    return json.loads(Path(path).read_text())["splits"]


def folds(split):
    """Sorted fold indices that have test rows."""
    return sorted({f for f in split.values() if f >= 0})


def attach(df, splits):
    """Add one column per split (fold index) to a dataset frame."""
    df = df.copy()
    ids = row_ids(df)
    for name, m in splits.items():
        df[f"fold_{name}"] = [m[i] for i in ids]
    return df


def check(df, splits):
    """Leakage / coverage checks; returns a list of problems (empty = fine)."""
    probs = []
    d = attach(df, splits)
    for name in ("group_kfold", "random_kfold"):
        c = d[f"fold_{name}"]
        if (c < 0).any():
            probs.append(f"{name}: some rows are never tested")
    per_group = d.groupby("group")["fold_group_kfold"].nunique()
    if (per_group > 1).any():
        probs.append(f"group_kfold: groups split across folds: {per_group[per_group > 1].index.tolist()}")
    nv = d[d["fold_novel"] == 0]
    if nv["origin"].isin(PUBLIC_ORIGINS).any() or not len(nv):
        probs.append("novel: test set empty or contains public kernels")
    for kern, g in d.groupby("kernel"):
        tr, te = g[g["fold_size_extrap"] < 0]["n"], g[g["fold_size_extrap"] == 0]["n"]
        if len(te) == 0 or len(tr) == 0 or tr.max() >= te.min():
            probs.append(f"size_extrap: {kern} test sizes are not all larger than train sizes")
    return probs


def summary(df, splits):
    d = attach(df, splits)
    L = []
    for name in splits:
        c = d[f"fold_{name}"]
        parts = []
        for f in folds(splits[name]):
            te = d[c == f]
            parts.append(f"fold {f}: {len(te)} test rows / {te['kernel'].nunique()} kernels / {te['group'].nunique()} groups")
        L.append(f"{name}: " + "; ".join(parts) + f"; never tested: {(c < 0).sum()}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(DATASET))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(SPLITS))
    args = ap.parse_args(argv)
    df = pd.read_csv(args.dataset)
    splits = make_splits(df, args.seed)
    probs = check(df, splits)
    if probs:
        print("\n".join(probs), file=sys.stderr)
        return 1
    Path(args.out).write_text(json.dumps({"seed": args.seed, "k": K, "dataset_rows": len(df),
                                          "splits": splits}, indent=0, sort_keys=True) + "\n")
    print(summary(df, splits))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
