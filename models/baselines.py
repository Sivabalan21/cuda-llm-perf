#!/usr/bin/env python3
"""Step 10: non-LLM baselines B0-B5, evaluated on every split in data/splits.json.

Every baseline is a function (train, test) -> predicted microseconds for the test
rows. `train` only ever holds rows of the other folds with status "ok", so
nothing from the test fold leaks into fitting.

  B0  median-per-size: median training label at the same size position (the
      kernel's 1st..6th sweep size) and block; falls back to the same size
      position, then the same block, then all rows. The floor.
  B1  roofline with ORACLE (ncu) counts, uncalibrated:
        t = max(F32/P32 + F64/P64, DRAM bytes / BW) + launch overhead
      with the measured ceilings (data/hw_spec.json, label conditions). The
      overhead is the batched one (1.88 us) if the predicted cold time is
      < 10 us (such configs are labelled in batched mode), else the cold one (2.94 us).
  B2  calibrated roofline + occupancy/waves (oracle counts, 5 parameters fitted
      on the training rows, robust least squares on log10 time):
        t = L + smoothmax(F/(a P), B/(b BW), I/(c Pint)) * ceil(w)/w * max(1, th/occ)
      F = FP32 + FP64-equivalent FLOPs, I = integer instructions (ncu),
      Pint = P32/2 (Turing: 64 INT32 lanes/SM, FMA counted as 2 FLOPs),
      w = waves (calculator), occ = theoretical occupancy (calculator).
  B3  XGBoost on STATIC features: SASS opcode-family histogram, ptxas resources,
      launch configuration (block, grid, log n), occupancy/waves from the calculator.
  B4  XGBoost on B3 + ORACLE ncu counts (FLOPs, integer instructions, DRAM bytes,
      arithmetic intensity, B1 roofline time). Measured times and throughput
      percentages are NOT used (they encode the label).
  B5  nearest-size extrapolation: the same kernel and block at its two largest
      training sizes, extrapolated on a log-log line. Only for size_extrap (in
      the other splits the kernel is not in training, or it would be a leak).
Both XGBoost models fit log10(label) with fixed hyper-parameters (no tuning on test folds).

    python models/baselines.py                       # all splits, all baselines
    python models/baselines.py --splits group_kfold --only B1 B2
Outputs: results/baselines/preds_<split>.csv, metrics.json, table.md
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import metrics as M  # noqa: E402
import splits as S  # noqa: E402

OUT = ROOT / "results" / "baselines"
SEED = 0


def ceilings(path=ROOT / "data" / "hw_spec.json"):
    h = json.loads(Path(path).read_text())
    c = h["ceilings"]["label_conditions"]
    return {"bw": c["dram_bw_gbs"] * 1e9, "p32": c["fp32_gflops"] * 1e9, "p64": c["fp64_gflops"] * 1e9,
            "over_cold": c["launch_overhead_cold_us"], "over_batched": c["launch_overhead_batched_us"],
            "sms": h["device"]["sm_count"]}


C = ceilings()


def add_size_idx(df):
    df = df.copy()
    df["size_idx"] = df.groupby("kernel")["n"].rank(method="dense").astype(int) - 1
    return df


# ------------------------------------------------------------------ B0
def b0(train, test):
    by_sb = train.groupby(["size_idx", "block"])["label_us"].median()
    by_s = train.groupby("size_idx")["label_us"].median()
    by_b = train.groupby("block")["label_us"].median()
    allm = train["label_us"].median()
    out = []
    for s, b in zip(test["size_idx"], test["block"]):
        v = by_sb.get((s, b), np.nan)
        if v != v:
            v = by_s.get(s, by_b.get(b, allm))
        out.append(v)
    return np.array(out, dtype=float)


# ------------------------------------------------------------------ B1
def roofline_us(d, c=C):
    flops_t = d["fp32_flops"].fillna(0) / c["p32"] + d["fp64_flops"].fillna(0) / c["p64"]
    mem_t = d["dram_bytes"].fillna(0) / c["bw"]
    return np.maximum(flops_t, mem_t).to_numpy(float) * 1e6


def b1(train, test, c=C):
    core = roofline_us(test, c)
    cold = core + c["over_cold"]
    return np.where(cold < 10, core + c["over_batched"], cold)


# ------------------------------------------------------------------ B2
B2_INIT = np.array([math.log(0.8), math.log(0.8), math.log(0.8), 3.0, 0.25])
B2_LO = np.array([math.log(0.01), math.log(0.01), math.log(0.01), 0.0, 0.01])
B2_HI = np.array([math.log(2.0), math.log(2.0), math.log(2.0), 50.0, 1.0])
SMOOTH_P = 8.0


def _b2_terms(d, c=C):
    f = d["fp32_flops"].fillna(0).to_numpy(float) + d["fp64_flops"].fillna(0).to_numpy(float) * c["p32"] / c["p64"]
    return {"t_f": f / c["p32"] * 1e6,
            "t_b": d["dram_bytes"].fillna(0).to_numpy(float) / c["bw"] * 1e6,
            "t_i": d["int_inst"].fillna(0).to_numpy(float) / (c["p32"] / 2) * 1e6,
            "tail": tail_factor(d["waves_calc"].to_numpy(float)),
            "occ": d["occupancy_calc"].to_numpy(float)}


def tail_factor(w):
    w = np.where(np.isfinite(w) & (w > 0), w, 1.0)
    return np.ceil(w) / w


def b2_model(p, t):
    a, b, g = np.exp(p[:3])
    L, th = p[3], p[4]
    parts = np.stack([t["t_f"] / a, t["t_b"] / b, t["t_i"] / g])
    scale = parts.max(axis=0)
    scale = np.where(scale > 0, scale, 1e-12)
    smax = scale * (((parts / scale) ** SMOOTH_P).sum(axis=0)) ** (1 / SMOOTH_P)
    return L + smax * t["tail"] * np.maximum(1.0, th / np.maximum(t["occ"], 1e-3))


def b2_fit(train):
    t = _b2_terms(train)
    y = np.log10(train["label_us"].to_numpy(float))
    res = optimize.least_squares(lambda p: np.log10(np.maximum(b2_model(p, t), 1e-6)) - y, B2_INIT,
                                 bounds=(B2_LO, B2_HI), loss="soft_l1", f_scale=0.05, max_nfev=2000)
    return res.x


def b2(train, test, params_log=None):
    p = b2_fit(train)
    if params_log is not None:
        a, b, g = np.exp(p[:3])
        params_log.append({"flop_eff": a, "bw_eff": b, "int_eff": g, "overhead_us": p[3], "occ_knee": p[4]})
    return b2_model(p, _b2_terms(test))


# ------------------------------------------------------------------ B3 / B4
def static_features(d):
    X = pd.DataFrame(index=d.index)
    for c in ["regs_alloc", "smem_static", "barriers", "spill_stores", "spill_loads", "block",
              "blocks_per_sm", "occupancy_calc"] + sorted(c for c in d.columns if c.startswith("sass_")):
        X[c] = d[c].astype(float)
    X["log2_n"] = np.log2(d["n"].astype(float))
    X["log2_grid"] = np.log2(d["grid"].astype(float).clip(lower=1))
    X["log2_threads"] = np.log2((d["grid"] * d["block"]).astype(float).clip(lower=1))
    X["log2_waves"] = np.log2(d["waves_calc"].astype(float).clip(lower=1e-6))
    X["tail"] = tail_factor(d["waves_calc"].to_numpy(float))
    return X


def oracle_features(d):
    X = static_features(d)
    for c in ["fp32_flops", "fp64_flops", "int_inst", "dram_read_bytes", "dram_write_bytes", "dram_bytes"]:
        X[f"log10_{c}"] = np.log10(d[c].astype(float).fillna(0) + 1)
    X["arith_intensity"] = d["arith_intensity"].astype(float)
    X["log10_roofline_us"] = np.log10(roofline_us(d) + 1e-3)
    return X


def _xgb(train, test, feats):
    import xgboost as xgb
    params = {"objective": "reg:squarederror", "max_depth": 5, "eta": 0.05, "subsample": 0.8,
              "colsample_bytree": 0.8, "min_child_weight": 3, "lambda": 1.0, "tree_method": "hist",
              "seed": SEED, "nthread": 4}
    dtr = xgb.DMatrix(feats(train), label=np.log10(train["label_us"].to_numpy(float)))
    booster = xgb.train(params, dtr, num_boost_round=500)
    return 10 ** booster.predict(xgb.DMatrix(feats(test)))


def b3(train, test):
    return _xgb(train, test, static_features)


def b4(train, test):
    return _xgb(train, test, oracle_features)


# ------------------------------------------------------------------ B5
def b5(train, test):
    out = []
    for k, b, n in zip(test["kernel"], test["block"], test["n"]):
        g = train[(train["kernel"] == k) & (train["block"] == b)].sort_values("n")
        if len(g) == 0:
            g = train[train["kernel"] == k].groupby("n", as_index=False)["label_us"].median().sort_values("n")
        if len(g) == 0:
            out.append(np.nan)
            continue
        if len(g) == 1:
            out.append(float(g["label_us"].iloc[-1]))
            continue
        (n1, t1), (n2, t2) = g[["n", "label_us"]].iloc[-2:].to_numpy(float)
        slope = math.log(t2 / t1) / math.log(n2 / n1)
        out.append(float(t2 * (n / n2) ** slope))
    return np.array(out, dtype=float)


BASELINES = {"B0": b0, "B1": b1, "B2": b2, "B3": b3, "B4": b4, "B5": b5}
ONLY_SPLIT = {"B5": {"size_extrap"}}


# ------------------------------------------------------------------ runner
def predict_split(df, split_map, methods, params_log=None):
    """Out-of-fold predictions for the rows tested in `split_map` (row_id -> fold)."""
    d = add_size_idx(df)
    d["fold"] = [split_map[r] for r in S.row_ids(d)]
    tested = d[d["fold"] >= 0].copy()
    for name, fn in methods.items():
        tested[name] = np.nan
        for f in S.folds(split_map):
            tr = d[(d["fold"] != f) & M.train_mask(d)]
            te_idx = tested.index[tested["fold"] == f]
            te = d.loc[te_idx]
            if name == "B2" and params_log is not None:
                tested.loc[te_idx, name] = fn(tr, te, params_log=params_log.setdefault(name, []))
            else:
                tested.loc[te_idx, name] = fn(tr, te)
    return tested


def table(results):
    hdr = ("| split | baseline | n | median abs log10 | gm ratio | MdAPE % | within 25% | within 2x | "
           "Spearman (median over kernels) | regret mean | regret p90 | top-1 hit | <10 us: median abs log10 |")
    L = [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    for split, per in results.items():
        for name, r in per.items():
            h, s = r["headline"], r["lt10us"]
            L.append(f"| {split} | {name} | {h['n'] - h['missing']} | {h['median_abs_log10']:.3f} | {h['gm_ratio']:.2f} | "
                     f"{h['mdape']:.1f} | {h['within_25']:.2f} | {h['within_2x']:.2f} | "
                     f"{h['rank']['spearman_median']:.3f} | {h['regret']['regret_mean']:.3f} | "
                     f"{h['regret']['regret_p90']:.3f} | {h['regret']['top1_hit']:.2f} | "
                     f"{s.get('median_abs_log10', float('nan')):.3f} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(M.DATASET))
    ap.add_argument("--splits", nargs="*", default=None, help="default: every split in data/splits.json")
    ap.add_argument("--only", nargs="*", default=None, help="baselines to run (default all)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    df = pd.read_csv(args.dataset)
    all_splits = S.load()
    names = args.splits or list(all_splits)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results, params = {}, {}
    for sp in names:
        methods = {k: f for k, f in BASELINES.items()
                   if (args.only is None or k in args.only) and sp in ONLY_SPLIT.get(k, {sp})}
        plog = {}
        pred = predict_split(df, all_splits[sp], methods, plog)
        pred[["kernel", "n", "block", "fold", "status", "label_us"] + list(methods)].to_csv(out / f"preds_{sp}.csv",
                                                                                          index=False)
        results[sp] = {k: M.evaluate(pred, pred=k) for k in methods}
        params[sp] = plog
        print(f"{sp}: " + ", ".join(f"{k} {results[sp][k]['headline']['median_abs_log10']:.3f}" for k in methods),
              flush=True)
    (out / "metrics.json").write_text(json.dumps({"results": results, "b2_params": params}, indent=1, default=float) + "\n")
    (out / "table.md").write_text(table(results))
    print(table(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
