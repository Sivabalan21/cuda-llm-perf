#!/usr/bin/env python3
"""Step 16: does ncu under-count DRAM writes while the data still fits in the L2?

1. Kernels whose written bytes are known exactly from the source (no LLM involved):
   ncu DRAM write bytes / exact bytes, against the size of the written data.
2. LLM write formulas vs ncu, binned by the LLM's written bytes relative to the L2 (5.5 MiB).

    python eval/write_check.py
Output: results/analysis/write_check.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
L2 = 5.5 * 2 ** 20
EXACT = {"vec_div": lambda n: 4 * n, "vec_mul": lambda n: 4 * n, "hb_silu": lambda n: 4 * n,
         "transpose_tiled": lambda n: 4 * n * n}          # one FP32 array written once
MODELS = ["gemini-3.1-pro-think", "gemini-3.5-flash-lite-think", "gemini-3.1-flash-lite-think", "gemma-4-31b"]


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    base = pd.read_csv(ROOT / "data" / "processed" / "dataset.csv")
    base = base[base["ncu_status"].eq("ok")]
    out = ["# ncu DRAM writes vs data size", "", "## Exact written bytes (block 256)", "",
           "| kernel | written (MiB) | written / L2 | ncu writes / exact |", "|---|---|---|---|"]
    for k, f in EXACT.items():
        for _, r in base[(base["kernel"] == k) & (base["block"] == 256)].sort_values("n").iterrows():
            w = f(r["n"])
            out.append(f"| {k} | {w / 2 ** 20:.2f} | {w / L2:.2f} | {r['dram_write_bytes'] / w:.3f} |")
    out += ["", "## LLM formula vs ncu, by LLM written bytes / L2", "",
            "| model | bin | rows | median log10(LLM/ncu) | median abs log10 | within 2x |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        d = base.merge(pd.read_csv(ROOT / "results" / "hybrid" / f"features_{m}.csv"), on=["kernel", "n", "block"])
        d = d[(d["llm_dram_write_bytes"] > 0) & (d["dram_write_bytes"] > 0)]
        e = np.log10(d["llm_dram_write_bytes"] / d["dram_write_bytes"])
        for b, g in e.groupby(pd.cut(d["llm_dram_write_bytes"] / L2, [0, .01, .1, .5, 1, 2, np.inf]), observed=True):
            out.append(f"| {m} | {b} | {len(g)} | {g.median():+.3f} | {g.abs().median():.3f} | "
                       f"{(g.abs() <= np.log10(2)).mean():.2f} |")
    (ROOT / "results" / "analysis" / "write_check.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
