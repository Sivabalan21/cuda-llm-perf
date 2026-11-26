#!/usr/bin/env python3
"""Nsight Compute feature pass: profile one kernel launch and parse the metrics.

This is the FEATURE pass, separate from the timing label (harness/timing.cuh).
Settings (verified on cuda2 with ncu 2024.3.2): --clock-control base,
--cache-control all, metrics from METRICS below. ncu writes a report file
(--export), which is then read back with `ncu --import --csv --page raw`, so
the program's own stdout never mixes with the CSV.

    source env/modules.sh
    python harness/profile_ncu.py --kernel '^vecadd$' --name vecadd_n16M \\
        -- build/smoke_vecadd --n 16777216 --reps 1 --warmup 0

Writes data/raw/ncu/<name>.csv (raw ncu CSV) and prints the derived features as
JSON (also saved as data/raw/ncu/<name>.json).
"""
import argparse
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "raw" / "ncu"

# Every name here was accepted by ncu 2024.3.2 on cuda2 (logs/day1/day1_cuda2.log).
METRICS = [
    "gpu__time_duration.sum",
    "sm__cycles_elapsed.avg.per_second",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_dadd_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_dmul_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_dfma_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_integer_pred_on.sum",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__maximum_warps_per_active_cycle_pct",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "launch__registers_per_thread",
    "launch__block_size",
    "launch__grid_size",
    "launch__occupancy_limit_registers",
]

# Scale factors to base units (bytes, ns, Hz). The raw page normally already
# uses base units; this only guards against auto-scaled output.
UNIT_SCALE = {
    "byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12,
    "ns": 1, "nsecond": 1, "us": 1e3, "usecond": 1e3, "ms": 1e6, "msecond": 1e6, "s": 1e9, "second": 1e9,
    "hz": 1, "Khz": 1e3, "Mhz": 1e6, "Ghz": 1e9,
}


def ncu_profile_cmd(app, kernel_regex, report, launch_skip=0, launch_count=1):
    return ["ncu", "--kernel-name", f"regex:{kernel_regex}",
            "--launch-skip", str(launch_skip), "--launch-count", str(launch_count),
            "--clock-control", "base", "--cache-control", "all",
            "--metrics", ",".join(METRICS),
            "--export", str(report), "--force-overwrite", *app]


def ncu_import_cmd(report):
    return ["ncu", "--import", str(report), "--csv", "--page", "raw"]


def unit_scale(unit):
    """Scale factor to base units. Handles compound units such as 'Kbyte/block'
    (ncu auto-scales launch__shared_mem_* to Kbyte/block once >= 1000 bytes)."""
    u = unit.strip()
    head = u.split("/")[0]
    if head in UNIT_SCALE:
        return UNIT_SCALE[head]
    if len(head) > 1 and head[0] in "KMGT" and head[1:] in ("byte", "inst", "warp", "cycle", "thread", "block"):
        return {"K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}[head[0]]
    return 1


def to_number(s, unit=""):
    """'1,635,000' -> 1635000.0; '' / 'n/a' -> None; scaled to base units."""
    s = s.strip().replace(",", "")
    if s in ("", "n/a", "N/A"):
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v * unit_scale(unit)


def parse_raw_csv(text):
    """Parse `ncu --csv --page raw` output into a list of {column: (value, unit)}.

    Format: header row, a units row (empty first cell), then one row per profiled launch.
    Lines not starting with '"' (ncu ==PROF== messages, program output) are ignored.
    """
    lines = [ln for ln in text.splitlines() if ln.startswith('"')]
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    if not rows or rows[0][0] != "ID":
        raise ValueError("no ncu raw CSV header found")
    header, body = rows[0], rows[1:]
    units = [""] * len(header)
    if body and body[0][0] == "":
        units, body = body[0], body[1:]
    out = []
    for r in body:
        if len(r) != len(header):
            raise ValueError(f"row has {len(r)} fields, header has {len(header)}")
        out.append({h: (v, u) for h, v, u in zip(header, r, units)})
    return out


def features(row):
    """Derived features from one parsed launch row (all in base units)."""
    def num(name):
        if name not in row:
            return None
        v, u = row[name]
        return to_number(v, u)

    def n0(name):
        v = num(name)
        return 0.0 if v is None else v

    op = "smsp__sass_thread_inst_executed_op_{}_pred_on.sum"
    fp32 = n0(op.format("fadd")) + n0(op.format("fmul")) + 2 * n0(op.format("ffma"))
    fp64 = n0(op.format("dadd")) + n0(op.format("dmul")) + 2 * n0(op.format("dfma"))
    rd, wr = num("dram__bytes_read.sum"), num("dram__bytes_write.sum")
    dram = None if rd is None or wr is None else rd + wr
    flops = fp32 + fp64
    return {
        "kernel_name": row.get("Kernel Name", ("", ""))[0],
        "block_dim": row.get("Block Size", ("", ""))[0],
        "grid_dim": row.get("Grid Size", ("", ""))[0],
        "ncu_time_ns": num("gpu__time_duration.sum"),
        "sm_clock_hz": num("sm__cycles_elapsed.avg.per_second"),
        "fp32_flops": fp32,
        "fp64_flops": fp64,
        "int_inst": num(op.format("integer")),
        "dram_read_bytes": rd,
        "dram_write_bytes": wr,
        "dram_bytes": dram,
        "arith_intensity": (flops / dram) if dram else None,
        "achieved_occupancy_pct": num("sm__warps_active.avg.pct_of_peak_sustained_active"),
        "theoretical_occupancy_pct": num("sm__maximum_warps_per_active_cycle_pct"),
        "sm_throughput_pct": num("sm__throughput.avg.pct_of_peak_sustained_elapsed"),
        "mem_throughput_pct": num("gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"),
        "regs_per_thread": num("launch__registers_per_thread"),
        "block_size": num("launch__block_size"),
        "grid_size": num("launch__grid_size"),
        "waves_per_sm": num("launch__waves_per_multiprocessor"),
        "smem_per_block_bytes": num("launch__shared_mem_per_block"),
        "occ_limit_blocks": num("launch__occupancy_limit_blocks"),
        "occ_limit_registers": num("launch__occupancy_limit_registers"),
        "occ_limit_shared_mem": num("launch__occupancy_limit_shared_mem"),
        "occ_limit_warps": num("launch__occupancy_limit_warps"),
    }


def profile(app, kernel_regex, name, launch_skip=0, launch_count=1, out_dir=OUT_DIR):
    env = dict(os.environ)
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    tmp = env.get("TMPDIR") or f"/tmp/{env.get('USER', 'user')}"
    env["TMPDIR"] = tmp  # ncu lock file lives here (the shared /tmp one may belong to another user)
    Path(tmp).mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as td:
        report = Path(td) / f"{name}.ncu-rep"
        p = subprocess.run(ncu_profile_cmd(app, kernel_regex, report, launch_skip, launch_count),
                           capture_output=True, text=True, env=env)
        if p.returncode != 0 or not report.exists():
            raise RuntimeError(f"ncu failed (exit {p.returncode}):\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
        csv_text = subprocess.run(ncu_import_cmd(report), capture_output=True, text=True,
                                  env=env, check=True).stdout
    (out_dir / f"{name}.csv").write_text(csv_text)
    feats = [features(r) for r in parse_raw_csv(csv_text)]
    (out_dir / f"{name}.json").write_text(json.dumps(feats, indent=2) + "\n")
    return feats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernel", required=True, help="regex for the kernel's (mangled-free) function name, e.g. '^vecadd$'")
    ap.add_argument("--name", required=True, help="output basename under data/raw/ncu/")
    ap.add_argument("--skip", type=int, default=0, help="matching launches to skip before profiling")
    ap.add_argument("--count", type=int, default=1, help="matching launches to profile")
    ap.add_argument("app", nargs=argparse.REMAINDER, help="-- program and its arguments")
    args = ap.parse_args(argv)
    app = args.app[1:] if args.app and args.app[0] == "--" else args.app
    if not app:
        ap.error("give the program to profile after --")
    feats = profile(app, args.kernel, args.name, args.skip, args.count)
    print(json.dumps(feats, indent=2))
    print(f"saved data/raw/ncu/{args.name}.csv and .json", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
