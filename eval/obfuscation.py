#!/usr/bin/env python3
"""Step 13 (RQ5): original vs identifier-obfuscated source, same model and strategy,
on the same 20 public kernels (kernels/obfuscated/). Predictions are the median over
samples (as in eval/llm_results.py); metrics from eval/metrics.py on the headline rows.

The delta is reported overall and per kernel (median |log10 error| per kernel, then
obfuscated minus original): > 0 means the model got worse without the names.
A paired Wilcoxon test over the 20 kernels is included as a first look (step 16 adds
bootstrap intervals).

    python eval/obfuscation.py
Outputs: results/obfuscation/{summary.md, summary.json, per_kernel.csv}
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import llm_results as LR  # noqa: E402
import metrics as M  # noqa: E402

OUT = ROOT / "results" / "obfuscation"
# (label, original run, obfuscated run)
PAIRS = [("3.5 Flash-Lite zero-shot", "step12_35lite", "step13_35lite_zero"),
         ("3.5 Flash-Lite CoT", "step12_35lite_cot", "step13_35lite_cot"),
         ("3.1 Pro zero-shot", "step12_pro_zero", "step13_pro_zero"),
         ("3.1 Pro CoT", "step12_pro_cot", "step13_pro_cot")]


def preds(run, kernels):
    s = [r for r in LR.load_samples(ROOT / "results" / "llm" / run / "samples.jsonl") if r["kernel"] in kernels]
    return LR.predictions(s)


def per_kernel_err(df):
    m = M.subsets(df)["headline"] & df["pred_us"].notna()
    d = df[m]
    return (np.log10(d["pred_us"]) - np.log10(d["label_us"])).abs().groupby(d["kernel"]).median()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kernels = sorted(p.name for p in (ROOT / "kernels" / "obfuscated").iterdir() if (p / "k.cu").exists())
    base = pd.read_csv(M.DATASET)
    base = base[base["kernel"].isin(kernels)]
    res, rows = {}, []
    for label, orig, obf in PAIRS:
        r = {}
        errs = {}
        for tag, run in (("original", orig), ("obfuscated", obf)):
            df = base.merge(preds(run, set(kernels)), on=M.KEYS, how="left")
            ev = M.evaluate(df)
            h = ev["headline"]
            r[tag] = {"coverage": h.get("coverage"), "median_abs_log10": h.get("median_abs_log10"),
                      "within_2x": h.get("within_2x"), "bias_log10": h.get("bias_log10"),
                      "regret_mean": h["regret"]["regret_mean"], "spearman": h["rank"]["spearman_median"]}
            errs[tag] = per_kernel_err(df)
        pk = pd.DataFrame(errs).dropna()
        pk["delta"] = pk["obfuscated"] - pk["original"]
        w = stats.wilcoxon(pk["obfuscated"], pk["original"]) if len(pk) >= 5 and (pk["delta"] != 0).any() else None
        r["delta_median_abs_log10"] = r["obfuscated"]["median_abs_log10"] - r["original"]["median_abs_log10"]
        r["kernels_worse"] = int((pk["delta"] > 0).sum())
        r["kernels"] = int(len(pk))
        r["wilcoxon_p"] = float(w.pvalue) if w is not None else float("nan")
        res[label] = r
        for k, v in pk.iterrows():
            rows.append({"setting": label, "kernel": k, **v.to_dict()})
    pd.DataFrame(rows).to_csv(out / "per_kernel.csv", index=False)
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    L = ["| setting | original | obfuscated | delta | kernels worse | Wilcoxon p | within 2x orig -> obf | "
         "regret orig -> obf |", "|" + "---|" * 8]
    for label, r in res.items():
        o, b = r["original"], r["obfuscated"]
        L.append(f"| {label} | {o['median_abs_log10']:.3f} | {b['median_abs_log10']:.3f} | "
                 f"{r['delta_median_abs_log10']:+.3f} | {r['kernels_worse']}/{r['kernels']} | {r['wilcoxon_p']:.3f} | "
                 f"{o['within_2x']:.2f} -> {b['within_2x']:.2f} | {o['regret_mean']:.3f} -> {b['regret_mean']:.3f} |")
    t = "\n".join(L) + "\n"
    (out / "summary.md").write_text(t, encoding="utf-8")
    print(f"{len(kernels)} kernels\n" + t)
    return 0


if __name__ == "__main__":
    sys.exit(main())
