#!/usr/bin/env python3
"""Step 8: join the sweep into one dataset + a QC report.

Inputs:  data/raw/sweep/<run>/timing.jsonl (labels), data/raw/sweep/<run>/ncu.jsonl
         (features), data/static/functions.csv (static features per compiled
         function), kernels/*/<name>/meta.yaml (tags, oracle formulas).
Outputs: data/processed/dataset.csv (one row per kernel x n x block) and
         logs/step8/qc_<run>.md.

    python harness/build_dataset.py --run sweep1                    # labels from sweep1
    python harness/build_dataset.py --run sweep1 --repeat sweep2    # + drift vs a repeat sweep
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sympy
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
import build as B  # noqa: E402
import occupancy as occ  # noqa: E402
from static_features import kernel_key  # noqa: E402

TAGS = ["group", "origin", "access_pattern", "uses_shared", "uses_atomics", "divergence", "precision",
        "bound_expected"]
NCU_COLS = ["ncu_time_ns", "sm_clock_hz", "fp32_flops", "fp64_flops", "int_inst", "dram_read_bytes",
            "dram_write_bytes", "dram_bytes", "arith_intensity", "achieved_occupancy_pct",
            "theoretical_occupancy_pct", "sm_throughput_pct", "mem_throughput_pct", "regs_per_thread",
            "smem_per_block_bytes", "waves_per_sm"]
_N = sympy.Symbol("n", positive=True)


def eval_formula(expr, n):
    """Evaluate a whitelisted sympy expression in n (no eval of arbitrary code)."""
    e = sympy.sympify(expr, locals={"n": _N, "log": sympy.log}, evaluate=True)
    if e.free_symbols - {_N}:
        raise ValueError(f"unexpected symbols in {expr!r}")
    return float(e.subs(_N, n))


def read_jsonl(path):
    rows = []
    for ln in Path(path).read_text().splitlines():
        try:
            rows.append(json.loads(ln))
        except json.JSONDecodeError:
            pass  # a line cut off by an interruption
    # keep the LAST record per configuration (a resumed run may repeat one)
    last = {}
    for r in rows:
        last[(r["kernel"], r["n"], r["block"])] = r
    return list(last.values())


def timing_frame(path):
    recs = []
    for r in read_jsonl(path):
        cold = next((x for x in r.get("rows", []) if x["mode"] == "cold"), {})
        bat = next((x for x in r.get("rows", []) if x["mode"] == "batched"), {})
        recs.append({
            "kernel": r["kernel"], "n": r["n"], "block": r["block"], "status": r["status"],
            "label_us": r.get("label_us"), "label_cv": r.get("label_cv"), "label_mode": r.get("label_mode"),
            "grid": r.get("grid", cold.get("grid")), "cold_us": cold.get("median_us"), "cold_cv": cold.get("cv"),
            "cold_iqr_us": cold.get("iqr_us"), "batched_us": bat.get("median_us"), "batched_cv": bat.get("cv"),
            "batch": bat.get("batch"), "attempts": r.get("attempts"), "other_procs": len(r.get("other_procs", [])),
            "sm_clock_mhz_before": pd.to_numeric(r.get("smi_before", {}).get("clocks.sm"), errors="coerce"),
            "sm_clock_mhz_after": pd.to_numeric(r.get("smi_after", {}).get("clocks.sm"), errors="coerce"),
            "temp_c_after": pd.to_numeric(r.get("smi_after", {}).get("temperature.gpu"), errors="coerce"),
            "timestamp": r.get("timestamp"),
        })
    return pd.DataFrame(recs)


def ncu_frame(path):
    recs = []
    for r in read_jsonl(path):
        d = {"kernel": r["kernel"], "n": r["n"], "block": r["block"], "ncu_status": r["status"]}
        if r["status"] == "ok":
            d["function_key"] = kernel_key(r["kernel_name"])
            d.update({c: r.get(c) for c in NCU_COLS})
        recs.append(d)
    return pd.DataFrame(recs)


def build(run, repeat=None):
    sweep = ROOT / "data" / "raw" / "sweep"
    df = timing_frame(sweep / run / "timing.jsonl")
    ncu_path = sweep / run / "ncu.jsonl"
    if ncu_path.exists():
        df = df.merge(ncu_frame(ncu_path), on=["kernel", "n", "block"], how="left")
    else:
        df["ncu_status"] = "missing"

    # tags + oracle formulas from meta.yaml
    metas = {k: yaml.safe_load((B.kernel_dir(k) / "meta.yaml").read_text()) for k in df["kernel"].unique()}
    for t in TAGS:
        df[t] = df["kernel"].map(lambda k, t=t: metas[k].get(t))
    df["kernel_function"] = df["kernel"].map(lambda k: metas[k]["kernel_function"])
    for col in ("fp32_flops", "dram_bytes"):
        df[f"oracle_{col}"] = [eval_formula(metas[k]["oracle_formulas"][col], n)
                               if "oracle_formulas" in metas[k] else np.nan for k, n in zip(df["kernel"], df["n"])]

    # static features per compiled function (join on program + function key)
    st = pd.read_csv(ROOT / "data" / "static" / "functions.csv")
    st = st.rename(columns={"program": "kernel"})
    if "function_key" not in df:
        df["function_key"] = np.nan
    # configs without an ncu row: use the kernel_function itself when it is not templated
    df["function_key"] = df["function_key"].fillna(df["kernel_function"])
    keep = ["kernel", "function_key", "regs", "regs_alloc", "smem_static", "spill_stores", "spill_loads", "barriers"] + \
        [c for c in st.columns if c.startswith("sass_")]
    df = df.merge(st[keep], on=["kernel", "function_key"], how="left")

    # occupancy + waves from the calculator (static: no profiler needed)
    calc = [occ.occupancy(int(b), int(r) if r == r else 16, int(s) if s == s else 0)
            for b, r, s in zip(df["block"], df["regs_alloc"], df["smem_static"])]
    df["blocks_per_sm"] = [c.blocks_per_sm for c in calc]
    df["occupancy_calc"] = [c.occupancy for c in calc]
    df["waves_calc"] = [occ.waves(g, c.blocks_per_sm) if g == g else np.nan for g, c in zip(df["grid"], calc)]

    if repeat:
        rep = timing_frame(sweep / repeat / "timing.jsonl")[["kernel", "n", "block", "status", "label_us"]]
        rep = rep.rename(columns={"status": "status_repeat", "label_us": "label_us_repeat"})
        df = df.merge(rep, on=["kernel", "n", "block"], how="left")
        df["drift_ratio"] = df["label_us_repeat"] / df["label_us"]
    return df.sort_values(["kernel", "n", "block"]).reset_index(drop=True)


def qc_report(df, run, repeat=None):
    ok = df[df["status"] == "ok"]
    L = [f"# QC report: sweep `{run}`" + (f" (repeat `{repeat}`)" if repeat else ""), ""]
    L.append(f"- configurations: {len(df)} from {df['kernel'].nunique()} kernels")
    L.append(f"- status: {df['status'].value_counts().to_dict()}")
    L.append(f"- ncu status: {df['ncu_status'].value_counts(dropna=False).to_dict()}")
    L.append(f"- static features joined: {df['regs_alloc'].notna().sum()} / {len(df)}")
    if len(ok):
        q = ok["label_cv"].quantile([0.5, 0.9, 0.99]).round(4).to_dict()
        L.append(f"- label CV (ok configs): median {q[0.5]}, p90 {q[0.9]}, p99 {q[0.99]}")
        L.append(f"- label < 2 us: {(ok['label_us'] < 2).sum()}; < 10 us: {(ok['label_us'] < 10).sum()}; "
                 f"batched labels: {(ok['label_mode'] == 'batched').sum()}")
        L.append(f"- label range: {ok['label_us'].min():.2f} us .. {ok['label_us'].max() / 1e3:.1f} ms")
        if "ncu_time_ns" in ok:
            big = ok[(ok["label_mode"] == "cold") & ok["ncu_time_ns"].notna()]
            ratio = big["ncu_time_ns"] / 1e3 / big["label_us"]
            if len(ratio):
                L.append(f"- ncu time / event label (cold labels): median {ratio.median():.3f}, "
                         f"IQR {ratio.quantile(0.25):.3f}-{ratio.quantile(0.75):.3f}, n={len(ratio)}")
    L.append(f"- configs with other processes on GPU 0: {(df['other_procs'] > 0).sum()}")
    clocks = pd.concat([df["sm_clock_mhz_before"], df["sm_clock_mhz_after"]]).dropna()
    if len(clocks):
        L.append(f"- SM clock seen by nvidia-smi: {sorted(clocks.astype(int).unique().tolist())} MHz; "
                 f"temperature {df['temp_c_after'].min():.0f}-{df['temp_c_after'].max():.0f} C")
    if repeat and "drift_ratio" in df:
        d = df["drift_ratio"].dropna()
        if len(d):
            L.append(f"- drift (repeat / label): median {d.median():.3f}, p5 {d.quantile(0.05):.3f}, "
                     f"p95 {d.quantile(0.95):.3f}, n={len(d)}")
    bad = df[df["status"] != "ok"]
    if len(bad):
        L += ["", "## Not ok", "", "| kernel | n | block | status | label_cv |", "|---|---|---|---|---|"]
        L += [f"| {r.kernel} | {r.n} | {r.block} | {r.status} | {r.label_cv} |" for r in bad.itertuples()]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--repeat", default=None, help="a second sweep run id, for drift")
    args = ap.parse_args(argv)
    df = build(args.run, args.repeat)
    out = ROOT / "data" / "processed" / "dataset.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    qc = qc_report(df, args.run, args.repeat)
    qpath = ROOT / "logs" / "step8" / f"qc_{args.run}.md"
    qpath.parent.mkdir(parents=True, exist_ok=True)
    qpath.write_text(qc)
    print(qc)
    print(f"wrote {out.relative_to(ROOT)} ({len(df)} rows) and {qpath.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
