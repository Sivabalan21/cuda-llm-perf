#!/usr/bin/env python3
"""Correctness check (step 5): every kernel vs. its CPU reference.

For each kernel in kernels/novel/ and kernels/public/: run `--check` at the 3 sizes in its
meta.yaml (block 256), plus the smallest size at blocks 64 and 1024. Then one
timed run at the middle size (block 256) as a sanity check of the timing path.

    source env/modules.sh
    python harness/check_kernels.py              # all kernels
    python harness/check_kernels.py vec_div      # some kernels
    python harness/check_kernels.py --no-time    # correctness only
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
import build as B  # noqa: E402

LOG_DIR = ROOT / "logs" / "kernel_checks"


def meta(name):
    return yaml.safe_load((B.kernel_dir(name) / "meta.yaml").read_text())


def run(name, n, block, check=True, timeout=600):
    cmd = [str(B.binary(name)), "--n", str(n), "--block", str(block)] + (["--check"] if check else [])
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    rows = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
    return {"name": name, "n": n, "block": block, "exit": p.returncode, "rows": rows,
            "stderr": p.stderr.strip()[-500:], "wall_s": round(time.time() - t0, 2)}


def plan(name, quick=False):
    m = meta(name)
    sizes, blocks = m["check_sizes"], m.get("valid_blocks", [64, 128, 256, 512, 1024])
    mid = 256 if 256 in blocks else blocks[len(blocks) // 2]
    cases = [(sizes[0], mid)] if quick else [(n, mid) for n in sizes]
    cases += [(sizes[0], b) for b in (min(blocks), max(blocks)) if b != mid]
    return cases


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="kernel names (default: all)")
    ap.add_argument("--no-time", action="store_true", help="skip the timed run at the middle size")
    ap.add_argument("--quick", action="store_true", help="smallest size only (used by the tests)")
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    names = args.names or B.kernel_names()
    results, fails = [], []
    print(f"{'kernel':>14} {'n':>11} {'block':>5} {'result':>7} {'wall_s':>7}  timing (median us / CV)")
    for name in names:
        try:
            B.build(name)
        except RuntimeError as e:
            print(f"{name:>14} BUILD FAILED\n{e}")
            fails.append(f"{name}: build")
            continue
        cases = [(n, b, True) for n, b in plan(name, args.quick)]
        if not args.no_time and not args.quick:
            cases.append((meta(name)["check_sizes"][1], plan(name)[0][1], False))
        for n, block, check in cases:
            r = run(name, n, block, check)
            results.append(r)
            ok = r["exit"] == 0 and r["rows"] and all(x["correct"] for x in r["rows"])
            if not ok:
                fails.append(f"{name} n={n} block={block}: exit {r['exit']} {r['stderr']}")
            timing = "" if check else "  ".join(f"{x['mode']}: {x['median_us']:.2f} / {x['cv']:.3f}" for x in r["rows"])
            print(f"{name:>14} {n:>11} {block:>5} {'ok' if ok else 'WRONG':>7} {r['wall_s']:>7}  {timing}")

    if not args.no_log:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        out = LOG_DIR / f"check_{platform.node().split('.')[0]}.jsonl"
        out.write_text("".join(json.dumps(r) + "\n" for r in results))
        print(f"saved {out.relative_to(ROOT)}")
    print("ALL CORRECT" if not fails else "FAILURES:\n  " + "\n  ".join(fails))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
