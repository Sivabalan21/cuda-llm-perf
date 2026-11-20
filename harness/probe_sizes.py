#!/usr/bin/env python3
"""Step 8a: probe every kernel at its LARGEST sweep size before the overnight sweep.

One run per kernel at max(sweep_sizes) with block 256 (or the middle valid
block) and few repetitions. Flags kernels whose single launch is slow
(> --slow-ms), that fail, run out of memory, or take too long in total (host
setup + CPU verification), so their sweep_sizes can be shrunk first.

    source env/modules.sh
    python harness/probe_sizes.py                # all kernels
    python harness/probe_sizes.py cs_nbody       # some kernels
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

LOG_DIR = ROOT / "logs" / "step8"
ALL_BLOCKS = [64, 128, 256, 512, 1024]


def meta(name):
    return yaml.safe_load((B.kernel_dir(name) / "meta.yaml").read_text())


def mid_block(m):
    blocks = m.get("valid_blocks", ALL_BLOCKS)
    return 256 if 256 in blocks else blocks[len(blocks) // 2]


def probe(name, timeout=900):
    m = meta(name)
    n, blk = max(m["sweep_sizes"]), mid_block(m)
    cmd = [str(B.binary(name)), "--n", str(n), "--block", str(blk), "--reps", "3", "--warmup", "1"]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        rows = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
        rc, err = p.returncode, p.stderr.strip()[-300:]
    except subprocess.TimeoutExpired:
        rows, rc, err = [], -1, f"timeout after {timeout}s"
    cold = next((r for r in rows if r["mode"] == "cold"), None)
    return {"name": name, "n": n, "block": blk, "exit": rc, "stderr": err, "wall_s": round(time.time() - t0, 1),
            "correct": bool(rows) and all(r["correct"] for r in rows),
            "cold_median_us": cold["median_us"] if cold else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="kernel names (default: all)")
    ap.add_argument("--slow-ms", type=float, default=100.0, help="flag single launches slower than this")
    ap.add_argument("--slow-wall-s", type=float, default=60.0, help="flag runs whose total wall time exceeds this")
    args = ap.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    names = args.names or B.kernel_names()
    for n in names:
        B.build(n)

    res, flags = [], []
    print(f"{'kernel':>22} {'n_max':>11} {'block':>5} {'launch_ms':>10} {'wall_s':>7}  status")
    for name in names:
        r = probe(name)
        res.append(r)
        status = []
        if r["exit"] != 0 or not r["correct"]:
            status.append(f"FAIL(exit {r['exit']}: {r['stderr'][-120:]})")
        if r["cold_median_us"] and r["cold_median_us"] / 1e3 > args.slow_ms:
            status.append("SLOW_LAUNCH")
        if r["wall_s"] > args.slow_wall_s:
            status.append("SLOW_WALL")
        if status:
            flags.append(name)
        ms = f"{r['cold_median_us'] / 1e3:.2f}" if r["cold_median_us"] else "-"
        print(f"{name:>22} {r['n']:>11} {r['block']:>5} {ms:>10} {r['wall_s']:>7}  {' '.join(status) or 'ok'}", flush=True)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out = LOG_DIR / f"probe_{platform.node().split('.')[0]}.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in res))
    print(f"saved {out.relative_to(ROOT)}")
    print("ALL OK" if not flags else f"FLAGGED ({len(flags)}): {' '.join(flags)}")
    return 0 if not flags else 1


if __name__ == "__main__":
    sys.exit(main())
