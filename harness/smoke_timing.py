#!/usr/bin/env python3
"""Step-2 smoke test of the timing harness (harness/timing.cuh) on the GPU.

Builds harness/smoke_vecadd.cu, runs it at three sizes, prints a table and
checks the step-2 criterion: the result is correct and the CV of the label
measurement is < 5% at every size. The label is the cold (L2-flushed,
one launch per sample) median, unless that median is below the batch
threshold (10 us), in which case it is the batched (warm-L2) median.

    source env/modules.sh
    python harness/smoke_timing.py                 # run, print, save log
    python harness/smoke_timing.py --sizes 65536   # custom sizes
"""
import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "harness" / "smoke_vecadd.cu"
BIN = ROOT / "build" / "smoke_vecadd"
LOG_DIR = ROOT / "logs" / "step2"
DEFAULT_SIZES = [1 << 16, 1 << 20, 1 << 24]  # 0.75 MB (fits L2), 12 MB, 192 MB moved
CV_LIMIT = 0.05


def build():
    BIN.parent.mkdir(parents=True, exist_ok=True)
    deps = [SRC, ROOT / "harness" / "timing.cuh", ROOT / "harness" / "stats.h"]
    if BIN.exists() and all(BIN.stat().st_mtime >= d.stat().st_mtime for d in deps):
        return
    subprocess.run(["nvcc", "-O3", "-arch=sm_75", "-I", str(ROOT / "harness"), str(SRC), "-o", str(BIN)],
                   check=True)


def run_size(n, block=256, reps=50):
    p = subprocess.run([str(BIN), "--n", str(n), "--block", str(block), "--reps", str(reps)],
                       capture_output=True, text=True)
    rows = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]
    if p.returncode != 0 or not rows:
        raise RuntimeError(f"smoke_vecadd failed for n={n} (exit {p.returncode}): {p.stderr.strip()}")
    return rows


def pick_label(rows):
    """Label row: cold unless a batched row exists (cold median was < threshold)."""
    batched = [r for r in rows if r["mode"] == "batched"]
    return batched[0] if batched else rows[0]


def check(all_rows):
    """Return a list of failure messages (empty = pass)."""
    fails = []
    for n, rows in all_rows.items():
        lab = pick_label(rows)
        if not lab["correct"]:
            fails.append(f"n={n}: wrong result")
        if not lab["cv"] < CV_LIMIT:
            fails.append(f"n={n}: label CV {lab['cv']:.3f} >= {CV_LIMIT}")
    return fails


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES, help="element counts")
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--no-log", action="store_true", help="do not write logs/step2/")
    args = ap.parse_args(argv)

    build()
    all_rows = {n: run_size(n, args.block, args.reps) for n in args.sizes}

    print(f"{'n':>10} {'mode':>8} {'batch':>5} {'median_us':>10} {'IQR_us':>8} {'CV':>7} {'GB/s':>7}  label")
    for n, rows in all_rows.items():
        lab = pick_label(rows)
        for r in rows:
            gbs = r["bytes_moved"] / (r["median_us"] * 1e3)
            print(f"{n:>10} {r['mode']:>8} {r['batch']:>5} {r['median_us']:>10.3f} {r['iqr_us']:>8.3f} "
                  f"{r['cv']:>7.4f} {gbs:>7.1f}  {'<--' if r is lab else ''}")

    if not args.no_log:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        out = LOG_DIR / f"smoke_timing_{platform.node().split('.')[0]}.jsonl"
        with out.open("w") as f:
            for rows in all_rows.values():
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        print(f"saved {out.relative_to(ROOT)}")

    fails = check(all_rows)
    print("PASS: correct and label CV < 5% at all sizes" if not fails else "FAIL:\n  " + "\n  ".join(fails))
    return 0 if not fails else 1


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    sys.exit(main())
