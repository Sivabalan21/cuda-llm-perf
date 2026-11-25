#!/usr/bin/env python3
"""Step 14: hybrid prediction (RQ3). The LLM extracts the work as formulas in n and
block (llm/prompts/hybrid_extract.j2); a time model turns them into a runtime.

Features. For every kernel, each sample's formulas are parsed safely (llm/parse.py:
token whitelist, then sympy; never eval) and evaluated at every (n, block) of the
dataset. Per configuration and quantity, the median over the samples whose formula
evaluated is used ("llm_*" columns). Missing or non-evaluable -> NaN (not filled).

Time models (the same as the baselines, with LLM counts in place of ncu counts):
  H1  roofline, uncalibrated:   B1 with llm FLOPs / DRAM bytes (+ launches x overhead)
  H2  calibrated roofline:      B2's 5-parameter model, fitted on the TRAINING folds'
                                llm features and labels (group_kfold), applied to test
  H3  XGBoost:                  B3 static features + log llm counts (B4 with llm counts)
Training folds use the LLM features of the training kernels (available without
measuring the test kernel), so H2/H3 never see test labels or test ncu counts.

Feature check (feature-vs-ncu). log10(llm / ncu) per row for FP32+FP64 FLOPs, DRAM
read, DRAM write, integer instructions; summarised as median |log10| and share within
2x, overall and per kernel (rows with both values > 0; zero/non-zero mismatches counted).

    python models/hybrid.py --run step14_pro step14_35lite step14_31lite
Outputs: results/hybrid/{features_<model>.csv, preds_<model>.csv, metrics.json, table.md, feature_error.md}
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "models"))
import baselines as BL  # noqa: E402
import metrics as M  # noqa: E402
import splits as S  # noqa: E402
from llm import parse as P  # noqa: E402

OUT = ROOT / "results" / "hybrid"
QUANT = {"fp32_flops": "llm_fp32_flops", "fp64_flops": "llm_fp64_flops", "int_ops": "llm_int_inst",
         "dram_bytes_read": "llm_dram_read_bytes", "dram_bytes_written": "llm_dram_write_bytes",
         "launches": "llm_launches"}


# ------------------------------------------------------------------ features
def load_hybrid_samples(run):
    last = {}
    for ln in (ROOT / "results" / "llm" / run / "samples.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if r.get("strategy") == "hybrid_extract":
            last[(r.get("model_cfg"), r["kernel"], r["sample"])] = r
    return list(last.values())


def features(samples, df):
    """DataFrame kernel, n, block, llm_* (median over valid samples), llm_k (samples used), plus answer tags."""
    by_kernel = {}
    for r in samples:
        if isinstance(r.get("answer"), dict):
            by_kernel.setdefault(r["kernel"], []).append(r["answer"])
    rows = []
    cfgs = df[["kernel", "n", "block"]].drop_duplicates()
    for k, g in cfgs.groupby("kernel"):
        answers = by_kernel.get(k, [])
        parsed = []
        for a in answers:
            exprs = {}
            for q in QUANT:
                try:
                    exprs[q] = P.safe_formula(a.get(q))
                except P.FormulaError:
                    pass
            parsed.append((exprs, a))
        for n, b in zip(g["n"], g["block"]):
            row = {"kernel": k, "n": int(n), "block": int(b), "llm_k": len(parsed)}
            for q, col in QUANT.items():
                vals = []
                for exprs, _ in parsed:
                    if q in exprs:
                        try:
                            v = P.eval_formula(exprs[q], int(n), int(b))
                        except (P.FormulaError, TypeError, ValueError, OverflowError, ZeroDivisionError):
                            continue
                        if v >= 0:
                            vals.append(v)
                row[col] = statistics.median(vals) if vals else np.nan
            tags = [a.get("access_pattern") for _, a in parsed]
            row["llm_access_pattern"] = max(sorted(set(map(str, tags))), key=[str(t) for t in tags].count) if tags else None  # sorted: deterministic ties
            rows.append(row)
    f = pd.DataFrame(rows)
    f["llm_dram_bytes"] = f["llm_dram_read_bytes"] + f["llm_dram_write_bytes"]
    return f


# ------------------------------------------------------------------ time models
def _as_ncu_names(d):
    """Copy llm_* features into the column names the baseline functions read."""
    x = d.copy()
    x["fp32_flops"], x["fp64_flops"] = x["llm_fp32_flops"], x["llm_fp64_flops"]
    x["dram_bytes"], x["int_inst"] = x["llm_dram_bytes"], x["llm_int_inst"]
    x["dram_read_bytes"], x["dram_write_bytes"] = x["llm_dram_read_bytes"], x["llm_dram_write_bytes"]
    x["arith_intensity"] = (x["fp32_flops"].fillna(0) + x["fp64_flops"].fillna(0)) / x["dram_bytes"].replace(0, np.nan)
    return x


def _usable(d):
    return d[["llm_fp32_flops", "llm_dram_bytes"]].notna().all(axis=1).to_numpy()


def h1(train, test, c=BL.C):
    t = _as_ncu_names(test)
    core = BL.roofline_us(t, c)
    launches = t["llm_launches"].fillna(1).clip(lower=1).to_numpy(float)
    cold = core + launches * c["over_cold"]
    out = np.where(cold < 10, core + launches * c["over_batched"], cold)
    return np.where(_usable(t), out, np.nan)


def h2(train, test):
    tr = _as_ncu_names(train)[_usable(train)]
    te = _as_ncu_names(test)
    p = BL.b2_fit(tr)
    return np.where(_usable(te), BL.b2_model(p, BL._b2_terms(te)), np.nan)


def h3(train, test):
    tr = _as_ncu_names(train)
    te = _as_ncu_names(test)
    feats = lambda d: BL.oracle_features(d).assign(  # noqa: E731
        log10_llm_launches=np.log10(d["llm_launches"].astype(float).fillna(1).clip(lower=1)))
    return BL._xgb(tr, te, feats)        # XGBoost handles NaN features natively


HYBRID = {"H1": h1, "H2": h2, "H3": h3}


# ------------------------------------------------------------------ feature check
FEATURE_PAIRS = {"flops (fp32 + fp64)": (["llm_fp32_flops", "llm_fp64_flops"], ["fp32_flops", "fp64_flops"]),
                 "dram read bytes": (["llm_dram_read_bytes"], ["dram_read_bytes"]),
                 "dram write bytes": (["llm_dram_write_bytes"], ["dram_write_bytes"]),
                 "dram bytes": (["llm_dram_bytes"], ["dram_bytes"]),
                 "integer instructions": (["llm_int_inst"], ["int_inst"])}


def feature_error(d):
    """{quantity: {...overall...}} and a per-kernel DataFrame of median |log10(llm/ncu)|."""
    d = d[d["ncu_status"].eq("ok") if "ncu_status" in d else slice(None)]
    summary, per_kernel = {}, {}
    for q, (lc, nc) in FEATURE_PAIRS.items():
        llm = d[lc].sum(axis=1, min_count=1)
        ncu = d[nc].sum(axis=1, min_count=1)
        ok = llm.notna() & ncu.notna()
        both = ok & (llm > 0) & (ncu > 0)
        zero_mismatch = int((ok & ((llm > 0) != (ncu > 0))).sum())
        e = np.log10(llm[both] / ncu[both])
        summary[q] = {"rows": int(both.sum()), "median_abs_log10": float(e.abs().median()) if len(e) else math.nan,
                      "median_log10": float(e.median()) if len(e) else math.nan,
                      "within_2x": float((e.abs() <= math.log10(2)).mean()) if len(e) else math.nan,
                      "within_10pct": float((e.abs() <= math.log10(1.1)).mean()) if len(e) else math.nan,
                      "zero_mismatch_rows": zero_mismatch, "missing_rows": int((~ok).sum())}
        per_kernel[q] = e.abs().groupby(d.loc[both, "kernel"]).median()
    return summary, pd.DataFrame(per_kernel)


# ------------------------------------------------------------------ runner
def run_model(df, split_map, feats):
    d = df.merge(feats, on=M.KEYS, how="left")
    return BL.predict_split(d, split_map, HYBRID), d


def table(res):
    hdr = ("| model | method | coverage | median abs log10 | gm ratio | within 2x | bias log10 | Spearman | "
           "regret mean | top-1 hit | <10 us median abs log10 |")
    L = [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    f = lambda x: "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"  # noqa: E731
    for (model, meth), r in res.items():
        h = r["headline"]
        L.append(f"| {model} | {meth} | {h.get('coverage', float('nan')):.2f} | {f(h.get('median_abs_log10'))} | "
                 f"{f(h.get('gm_ratio'))} | {f(h.get('within_2x'))} | {f(h.get('bias_log10'))} | "
                 f"{f(h['rank']['spearman_median'])} | {f(h['regret']['regret_mean'])} | {f(h['regret']['top1_hit'])} | "
                 f"{f(r['lt10us'].get('median_abs_log10'))} |")
    return "\n".join(L) + "\n"


def feature_table(fe):
    L = ["| model | quantity | rows | median abs log10 | median log10 (bias) | within 10% | within 2x | "
         "zero/non-zero mismatch | missing |", "|" + "---|" * 9]
    for model, s in fe.items():
        for q, v in s.items():
            L.append(f"| {model} | {q} | {v['rows']} | {v['median_abs_log10']:.3f} | {v['median_log10']:+.3f} | "
                     f"{v['within_10pct']:.2f} | {v['within_2x']:.2f} | {v['zero_mismatch_rows']} | {v['missing_rows']} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs="+", required=True, help="runs under results/llm/ with hybrid_extract samples")
    ap.add_argument("--split", default="group_kfold")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(M.DATASET)
    split_map = S.load()[args.split]
    res, fe, quality = {}, {}, {}
    for run in args.run:
        samples = load_hybrid_samples(run)
        for model in sorted({r.get("model_cfg") for r in samples}):
            ss = [r for r in samples if r.get("model_cfg") == model]
            feats = features(ss, df)
            feats.to_csv(out / f"features_{model}.csv", index=False)
            pred, d = run_model(df, split_map, feats)
            pred[["kernel", "n", "block", "fold", "status", "label_us"] + list(HYBRID)].to_csv(
                out / f"preds_{model}.csv", index=False)
            for meth in HYBRID:
                res[(model, meth)] = M.evaluate(pred, pred=meth)
            fe[model], per_k = feature_error(d)
            per_k.to_csv(out / f"feature_error_per_kernel_{model}.csv")
            st = pd.Series([r.get("status") for r in ss]).value_counts().to_dict()
            quality[model] = {"samples": len(ss), "kernels": len({r["kernel"] for r in ss}), "status": st}
            print(f"{model}: " + ", ".join(f"{m} {res[(model, m)]['headline']['median_abs_log10']:.3f}"
                                            for m in HYBRID) + f"; answers {st}", flush=True)
    (out / "metrics.json").write_text(json.dumps({"results": {f"{m} / {k}": v for (m, k), v in res.items()},
                                                  "feature_error": fe, "answers": quality}, indent=1,
                                                 default=float) + "\n", encoding="utf-8")
    (out / "table.md").write_text(table(res), encoding="utf-8")
    (out / "feature_error.md").write_text(feature_table(fe), encoding="utf-8")
    print(table(res))
    print(feature_table(fe))
    return 0


if __name__ == "__main__":
    sys.exit(main())
