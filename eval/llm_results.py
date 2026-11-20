#!/usr/bin/env python3
"""Step 12: evaluate LLM direct predictions next to the baselines.

Reads results/llm/<run>/samples.jsonl (one line per kernel x sample; for a
re-run, the last line per (model_cfg, strategy, kernel, sample) wins), builds
predictions as the MEDIAN over samples of log10(runtime) (RAIL: the
Bayes-optimal readout for absolute error), and evaluates with eval/metrics.py
on the same rows as the baselines (results/baselines/preds_group_kfold.csv,
out-of-fold). Also reported:
  - single-sample metrics (sample 0 only), to show what the median of K buys;
  - 80% interval coverage (median of the per-sample bounds);
  - answer quality: share of samples that were ok / incomplete / unparsable.

    python eval/llm_results.py --run step12 step12_cot step12_fewshot --out results/llm/step12_summary
Outputs: <out>/summary.json and summary.md (default <out> = the first run's folder)
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import metrics as M  # noqa: E402

BASELINE_PREDS = ROOT / "results" / "baselines" / "preds_group_kfold.csv"
BASELINES_SHOWN = ["B0", "B1", "B2", "B3", "B4"]


def load_samples(path):
    last = {}
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        cfg = r.get("model_cfg") or r.get("model")
        last[(cfg, r["strategy"], r["kernel"], r["sample"])] = {**r, "model_cfg": cfg}
    return list(last.values())


def predictions(samples, max_samples=None):
    """DataFrame kernel,n,block,pred_us,lo_us,hi_us,k from the median over samples."""
    acc = {}
    for r in samples:
        if max_samples is not None and r["sample"] >= max_samples:
            continue
        iv = r.get("interval_log10_us", {})
        for key, v in (r.get("pred_log10_us") or {}).items():
            a = acc.setdefault((r["kernel"], key), {"p": [], "lo": [], "hi": []})
            a["p"].append(v)
            if key in iv:
                a["lo"].append(iv[key][0])
                a["hi"].append(iv[key][1])
    rows = []
    for (k, key), a in acc.items():
        n, b = key.split("|")
        rows.append({"kernel": k, "n": int(n), "block": int(b), "pred_us": 10 ** statistics.median(a["p"]),
                     "lo_us": 10 ** statistics.median(a["lo"]) if a["lo"] else np.nan,
                     "hi_us": 10 ** statistics.median(a["hi"]) if a["hi"] else np.nan, "k": len(a["p"])})
    return pd.DataFrame(rows, columns=["kernel", "n", "block", "pred_us", "lo_us", "hi_us", "k"])


def coverage(df):
    m = M.subsets(df)["headline"] & df["lo_us"].notna()
    d = df[m]
    return float(((d["label_us"] >= d["lo_us"]) & (d["label_us"] <= d["hi_us"])).mean()) if len(d) else float("nan")


def answer_quality(samples):
    st = pd.Series([r.get("status") for r in samples])
    return {"samples": int(len(st)), **{f"share_{k}": float(v) for k, v in st.value_counts(normalize=True).items()}}


def evaluate_run(runs):
    runs = [runs] if isinstance(runs, str) else runs
    samples = [r for run in runs for r in load_samples(ROOT / "results" / "llm" / run / "samples.jsonl")]
    base = pd.read_csv(M.DATASET)
    out = {}
    for (cfg, strategy) in sorted({(r["model_cfg"], r["strategy"]) for r in samples}):
        if not strategy.startswith("direct"):
            continue
        ss = [r for r in samples if r["model_cfg"] == cfg and r["strategy"] == strategy]
        p = predictions(ss)
        df = base.merge(p, on=M.KEYS, how="left")
        res = M.evaluate(df)
        res["interval_coverage_80"] = coverage(df)
        p1 = predictions(ss, max_samples=1).rename(columns={"pred_us": "pred1_us"})[M.KEYS + ["pred1_us"]]
        res["single_sample"] = M.pointwise(*_cols(base.merge(p1, on=M.KEYS, how="left"), "pred1_us"))
        res["answers"] = answer_quality(ss)
        res["kernels"] = len({r["kernel"] for r in ss})
        res["samples_per_kernel"] = max(r["sample"] for r in ss) + 1
        out[f"{strategy} / {cfg}"] = res
    bp = pd.read_csv(BASELINE_PREDS)
    for b in BASELINES_SHOWN:
        df = base.merge(bp[M.KEYS + [b]].rename(columns={b: "pred_us"}), on=M.KEYS, how="left")
        out[f"{b} (baseline, group_kfold)"] = M.evaluate(df)
    return out


def _cols(df, col):
    m = M.subsets(df)["headline"]
    return df.loc[m, col], df.loc[m, "label_us"]


def table(res):
    hdr = ("| method | coverage | median abs log10 | gm ratio | within 2x | bias log10 | Spearman (kernel median) | "
           "regret mean | top-1 hit | <10 us median abs log10 | 1-sample median abs log10 | 80% interval coverage |")
    L = [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    f = lambda x: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"  # noqa: E731
    for name, r in res.items():
        h = r["headline"]
        L.append(f"| {name} | {h.get('coverage', float('nan')):.2f} | {f(h.get('median_abs_log10'))} | "
                 f"{f(h.get('gm_ratio'))} | {f(h.get('within_2x'))} | {f(h.get('bias_log10'))} | "
                 f"{f(h['rank']['spearman_median'])} | {f(h['regret']['regret_mean'])} | {f(h['regret']['top1_hit'])} | "
                 f"{f(r['lt10us'].get('median_abs_log10'))} | "
                 f"{f(r.get('single_sample', {}).get('median_abs_log10'))} | {f(r.get('interval_coverage_80'))} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs="+", required=True, help="one or more runs under results/llm/")
    ap.add_argument("--out", default=None, help="folder for summary.* (default: the first run's folder)")
    args = ap.parse_args(argv)
    res = evaluate_run(args.run)
    d = Path(args.out) if args.out else ROOT / "results" / "llm" / args.run[0]
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    t = table(res)
    (d / "summary.md").write_text(t, encoding="utf-8")
    print(t)
    for name, r in res.items():
        if "answers" in r:
            print(f"{name}: kernels {r['kernels']}, K={r['samples_per_kernel']}, answers {r['answers']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
