#!/usr/bin/env python3
"""Step 16: collect every prediction into one long table for analysis and figures.

Sources (all out-of-fold / never fitted on the test kernel):
  baselines   results/baselines/preds_group_kfold.csv          B0..B4
  direct LLM  results/llm/<run>/samples.jsonl (RUNS below)     median over samples
  hybrid      results/hybrid/preds_<model>.csv                 H1..H3
  variants    obfuscated (step 13) and ablations (step 16) runs, tagged in `variant`
A run that does not exist yet is skipped with a note (never filled in).

    python eval/collect.py
Output: results/analysis/all_preds.csv with columns
  kernel, n, block, method, family, model, strategy, variant, pred_us
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import llm_results as LR  # noqa: E402
import metrics as M  # noqa: E402

OUT = ROOT / "results" / "analysis"
MODELS = {"gemini-3.1-flash-lite-think": "3.1 Flash-Lite", "gemini-3.5-flash-lite-think": "3.5 Flash-Lite",
          "gemini-3.1-pro-think": "3.1 Pro", "gemma-4-31b": "Gemma 4 31B"}
STRAT = {"direct_zero": "zero-shot", "direct_cot": "CoT", "direct_fewshot": "few-shot"}
# run folder -> variant ("" = the main step 12 setting)
RUNS = {"step12": "", "step12_cot": "", "step12_fewshot": "", "step12_35lite": "", "step12_35lite_cot": "",
        "step12_35lite_fewshot": "", "step12_pro_zero": "", "step12_pro_cot": "", "step12_pro_fewshot": "",
        "gemma_direct_zero": "", "gemma_direct_fewshot": "", "gemma_direct_cot": "",
        "step13_35lite_zero": "obfuscated", "step13_35lite_cot": "obfuscated", "step13_pro_zero": "obfuscated",
        "step13_pro_cot": "obfuscated",
        "abl_no_gpu_35lite": "no GPU specs", "abl_no_grid_35lite": "no grid", "abl_no_gpu_pro": "no GPU specs",
        "abl_no_grid_pro": "no grid"}
BASELINE_NAMES = {"B0": "B0 median-by-size", "B1": "B1 roofline (ncu)", "B2": "B2 calibrated roofline (ncu)",
                  "B3": "B3 XGBoost static", "B4": "B4 XGBoost + ncu"}
FINETUNE = {"out_lora": "Qwen 1.5B LoRA", "out_frozen": "Qwen 1.5B frozen + head"}
HYBRID_NAMES = {"H1": "hybrid H1 roofline", "H2": "hybrid H2 calibrated", "H3": "hybrid H3 XGBoost"}


def collect(min_kernels=1):
    rows = []
    bp = pd.read_csv(ROOT / "results" / "baselines" / "preds_group_kfold.csv")
    for b, name in BASELINE_NAMES.items():
        rows.append(bp[M.KEYS].assign(method=name, family="baseline", model="—", strategy=b, variant="",
                                      pred_us=bp[b]))
    for run, variant in RUNS.items():
        f = ROOT / "results" / "llm" / run / "samples.jsonl"
        if not f.exists():
            print(f"skip {run}: not run yet")
            continue
        samples = LR.load_samples(f)
        for cfg in sorted({r["model_cfg"] for r in samples}):
            for strat in sorted({r["strategy"] for r in samples if r["model_cfg"] == cfg}):
                ss = [r for r in samples if r["model_cfg"] == cfg and r["strategy"] == strat]
                p = LR.predictions(ss)
                if p["kernel"].nunique() < min_kernels:
                    continue
                label = f"{MODELS.get(cfg, cfg)} {STRAT.get(strat, strat)}" + (f" [{variant}]" if variant else "")
                rows.append(p[M.KEYS].assign(method=label, family=MODELS.get(cfg, cfg), model=cfg,
                                             strategy=STRAT.get(strat, strat), variant=variant, pred_us=p["pred_us"]))
    for cfg, mname in MODELS.items():
        f = ROOT / "results" / "hybrid" / f"preds_{cfg}.csv"
        if not f.exists():
            print(f"skip hybrid {cfg}: not run yet")
            continue
        hp = pd.read_csv(f)
        for h, hname in HYBRID_NAMES.items():
            rows.append(hp[M.KEYS].assign(method=f"{mname} {hname}", family=mname, model=cfg, strategy=h,
                                          variant="", pred_us=hp[h]))
    for d, name in FINETUNE.items():                        # step 17 (trained on the other folds only)
        f = ROOT / "results" / "finetune" / d / "preds.csv"
        if not f.exists():
            print(f"skip fine-tuning {d}: not run")
            continue
        fp = pd.read_csv(f)
        rows.append(fp[M.KEYS].assign(method=name, family="Qwen 1.5B", model="Qwen2.5-Coder-1.5B", strategy=d,
                                      variant="", pred_us=fp["pred_us"]))
    return pd.concat(rows, ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    allp = collect()
    allp.to_csv(OUT / "all_preds.csv", index=False)
    print(f"{allp['method'].nunique()} methods, {len(allp)} rows -> {OUT / 'all_preds.csv'}")
    return 0


if __name__ == "__main__":
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        sys.exit(0)
    sys.exit(main())
