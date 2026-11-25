#!/usr/bin/env python3
"""Step 17: export one JSON line per kernel for finetune/train_lora.py (source, configurations, labels, fold).

    python finetune/make_data.py            # writes finetune/data.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "harness", ROOT / "eval"):
    sys.path.insert(0, str(p))
import splits as S  # noqa: E402
from llm import context as CX  # noqa: E402


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    df = pd.read_csv(ROOT / "data" / "processed" / "dataset.csv")
    sp = S.load()["group_kfold"]
    df["fold"] = [sp[r] for r in S.row_ids(df)]
    out = ROOT / "finetune" / "data.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for k, g in df.groupby("kernel"):
            assert g["fold"].nunique() == 1 and g["fold"].iloc[0] >= 0
            cfgs = [{"n": int(r.n), "block": int(r.block), "grid": int(r.grid), "label_us": float(r.label_us),
                     "ok": r.status == "ok"} for r in g.sort_values(["n", "block"]).itertuples()]
            f.write(json.dumps({"kernel": k, "fold": int(g["fold"].iloc[0]), "source": CX.kernel_source(k),
                                "n_meaning": CX.meta(k)["n_meaning"], "configs": cfgs}) + "\n")
    print(f"{df['kernel'].nunique()} kernels, {len(df)} configurations -> {out}")


if __name__ == "__main__":
    main()
