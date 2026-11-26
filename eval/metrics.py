#!/usr/bin/env python3
"""Step 9: evaluation metrics for runtime predictions.

Point accuracy (pred vs label, both in microseconds):
  median_abs_log10   PRIMARY: median |log10(pred / label)|
  gm_ratio           10 ** mean |log10(pred / label)|  (geometric-mean factor off)
  bias_log10         median signed log10(pred / label)  (> 0: over-predicts)
  mdape, mape        median / mean |pred / label - 1| * 100
  within_10/25/50    share with |pred / label - 1| <= 10 / 25 / 50 %
  within_2x          share with max(pred/label, label/pred) <= 2
Trend fidelity: Spearman and Kendall tau computed WITHIN each kernel over its
  rows, summarised as median and IQR over kernels (kernels where pred or label is
  constant give NaN and are counted, not dropped silently); plus global values.
Block-size choice: for every (kernel, n) with >= 2 blocks, regret =
  t(predicted-best block) / t(true-best block) - 1, reported as mean and p90, and
  top-1 hit rate. Ties in the prediction are averaged over the tied blocks (a
  constant predictor gets the expected regret of a random pick, not a lucky one).

Subsets (evaluation rules, see the report): only status == "ok" rows are evaluated;
  "headline" = label >= 2 us; "lt10us" = 2 <= label < 10 us (reported separately);
  "ge10us" = label >= 10 us.
Rows whose prediction is missing or <= 0 are not scored; their count is reported
  as `missing` and `coverage` so a method that skips hard rows is visible.

    python eval/metrics.py --pred predictions.csv          # columns kernel,n,block,pred_us
    python eval/metrics.py --pred p.csv --split group_kfold --json out.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "processed" / "dataset.csv"
KEYS = ["kernel", "n", "block"]


def train_mask(df):
    """Rows a model may train on (measurements that passed the CV gate)."""
    return df["status"] == "ok"


def subsets(df, label="label_us"):
    ok = df["status"] == "ok"
    return {
        "headline": ok & (df[label] >= 2),
        "lt10us": ok & (df[label] >= 2) & (df[label] < 10),
        "ge10us": ok & (df[label] >= 10),
    }


def _valid(pred):
    p = pd.to_numeric(pd.Series(pred), errors="coerce").to_numpy(dtype=float)
    return np.isfinite(p) & (p > 0)


def pointwise(pred, true):
    pred, true = np.asarray(pred, dtype=float), np.asarray(true, dtype=float)
    v = _valid(pred)
    p, t = pred[v], true[v]
    out = {"n": int(len(pred)), "missing": int((~v).sum()), "coverage": float(v.mean()) if len(v) else float("nan")}
    if not len(p):
        return out
    le = np.log10(p / t)
    ae = np.abs(le)
    rel = np.abs(p / t - 1)
    out.update(
        median_abs_log10=float(np.median(ae)),
        mean_abs_log10=float(ae.mean()),
        gm_ratio=float(10 ** ae.mean()),
        bias_log10=float(np.median(le)),
        mdape=float(np.median(rel) * 100),
        mape=float(rel.mean() * 100),
        within_10=float((rel <= 0.10 + 1e-12).mean()),
        within_25=float((rel <= 0.25 + 1e-12).mean()),
        within_50=float((rel <= 0.50 + 1e-12).mean()),
        within_2x=float((ae <= np.log10(2) + 1e-12).mean()),
    )
    return out


def _rank_corr(p, t):
    if len(p) < 3 or np.all(p == p[0]) or np.all(t == t[0]):
        return np.nan, np.nan
    return stats.spearmanr(p, t).statistic, stats.kendalltau(p, t).statistic


def per_kernel_rank(df, pred="pred_us", label="label_us"):
    rows = []
    for k, g in df.groupby("kernel"):
        g = g[_valid(g[pred])]
        rho, tau = _rank_corr(g[pred].to_numpy(float), g[label].to_numpy(float))
        rows.append({"kernel": k, "n_rows": len(g), "spearman": rho, "kendall": tau})
    return pd.DataFrame(rows)


def rank_summary(df, pred="pred_us", label="label_us"):
    pk = per_kernel_rank(df, pred, label)
    out = {"kernels": int(len(pk)), "kernels_nan": int(pk["spearman"].isna().sum())}
    for c in ("spearman", "kendall"):
        s = pk[c].dropna()
        out[f"{c}_median"] = float(s.median()) if len(s) else float("nan")
        out[f"{c}_q25"] = float(s.quantile(0.25)) if len(s) else float("nan")
        out[f"{c}_q75"] = float(s.quantile(0.75)) if len(s) else float("nan")
    v = df[_valid(df[pred])]
    g_rho, g_tau = _rank_corr(v[pred].to_numpy(float), v[label].to_numpy(float))
    out.update(global_spearman=float(g_rho), global_kendall=float(g_tau))
    return out


def block_regret(df, pred="pred_us", label="label_us"):
    """One row per (kernel, n) with >= 2 blocks: regret and hit (tie-averaged)."""
    rows = []
    for (k, n), g in df.groupby(["kernel", "n"]):
        if len(g) < 2:
            continue
        p, t = g[pred].to_numpy(float), g[label].to_numpy(float)
        v = _valid(p)
        if not v.all():                      # cannot choose a block without every candidate's prediction
            rows.append({"kernel": k, "n": n, "blocks": len(g), "regret": np.nan, "hit": np.nan})
            continue
        best_t = t.min()
        chosen = np.flatnonzero(np.isclose(p, p.min(), rtol=1e-9, atol=0))
        rows.append({"kernel": k, "n": n, "blocks": len(g),
                     "regret": float(np.mean(t[chosen] / best_t - 1)),
                     "hit": float(np.mean(t[chosen] == best_t))})
    return pd.DataFrame(rows, columns=["kernel", "n", "blocks", "regret", "hit"])


def regret_summary(df, pred="pred_us", label="label_us"):
    r = block_regret(df, pred, label)
    s = r["regret"].dropna()
    return {"pairs": int(len(r)), "pairs_missing": int(r["regret"].isna().sum()),
            "regret_mean": float(s.mean()) if len(s) else float("nan"),
            "regret_median": float(s.median()) if len(s) else float("nan"),
            "regret_p90": float(s.quantile(0.9)) if len(s) else float("nan"),
            "top1_hit": float(r["hit"].dropna().mean()) if len(s) else float("nan")}


def evaluate(df, pred="pred_us", label="label_us"):
    """All metrics on each subset. `df` holds dataset rows plus a prediction column."""
    out = {}
    for name, m in subsets(df, label).items():
        d = df[m]
        res = pointwise(d[pred], d[label])
        if name != "lt10us":                 # trends / block choice need the full range of a kernel
            res["rank"] = rank_summary(d, pred, label)
            res["regret"] = regret_summary(d, pred, label)
        out[name] = res
    return out


def join_predictions(pred_df, dataset=DATASET):
    df = pd.read_csv(dataset)
    pred_df = pred_df[KEYS + ["pred_us"]]
    dup = pred_df.duplicated(KEYS)
    if dup.any():
        raise ValueError(f"{dup.sum()} duplicate predictions for the same (kernel, n, block)")
    return df.merge(pred_df, on=KEYS, how="left")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="CSV with columns kernel,n,block,pred_us")
    ap.add_argument("--dataset", default=str(DATASET))
    ap.add_argument("--split", default=None, help="restrict to rows tested in this split (data/splits.json)")
    ap.add_argument("--json", default=None, help="also write the metrics here")
    args = ap.parse_args(argv)
    df = join_predictions(pd.read_csv(args.pred), args.dataset)
    if args.split:
        sys.path.insert(0, str(ROOT / "eval"))
        import splits as S
        df = S.attach(df, {args.split: S.load()[args.split]})
        df = df[df[f"fold_{args.split}"] >= 0]
    res = evaluate(df)
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.json:
        Path(args.json).write_text(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
