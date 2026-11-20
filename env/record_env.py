#!/usr/bin/env python3
"""Record toolchain versions and GPU properties into data/hw_spec.json.

Run on the measurement machine after `source env/modules.sh`:

    python env/record_env.py            # writes data/hw_spec.json
    python env/record_env.py --print    # print only, write nothing

Existing keys in hw_spec.json that this script does not own (e.g. the
empirical ceilings added in step 4) are kept.
"""
import argparse
import csv
import datetime as dt
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEVPROPS_SRC = ROOT / "env" / "devprops.cu"
DEVPROPS_BIN = ROOT / "build" / "devprops"
OUT = ROOT / "data" / "hw_spec.json"

SMI_FIELDS = [
    "index", "name", "pci.bus_id", "driver_version", "vbios_version",
    "memory.total", "clocks.max.sm", "clocks.max.memory", "power.default_limit",
]


def run(cmd):
    """Run a command and return stdout (raises on failure)."""
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def parse_nvcc_version(text):
    """'... release 12.6, V12.6.85' -> '12.6.85'."""
    m = re.search(r"\bV(\d+\.\d+\.\d+)", text)
    if not m:
        raise ValueError("cannot parse nvcc version")
    return m.group(1)


def parse_ncu_version(text):
    """'Version 2024.3.2.0 (build 34861637)' -> '2024.3.2.0'."""
    m = re.search(r"Version\s+(\d+(?:\.\d+)+)", text)
    if not m:
        raise ValueError("cannot parse ncu version")
    return m.group(1)


def parse_smi_csv(text, fields=SMI_FIELDS):
    """Parse `nvidia-smi --format=csv,noheader,nounits` output into dicts."""
    rows = []
    for rec in csv.reader(io.StringIO(text.strip())):
        if not rec:
            continue
        vals = [v.strip() for v in rec]
        if len(vals) != len(fields):
            raise ValueError(f"expected {len(fields)} fields, got {len(vals)}: {vals}")
        rows.append(dict(zip(fields, vals)))
    return rows


def build_devprops():
    DEVPROPS_BIN.parent.mkdir(parents=True, exist_ok=True)
    if not DEVPROPS_BIN.exists() or DEVPROPS_BIN.stat().st_mtime < DEVPROPS_SRC.stat().st_mtime:
        run(["nvcc", "-O3", "-arch=sm_75", str(DEVPROPS_SRC), "-o", str(DEVPROPS_BIN)])
    return json.loads(run([str(DEVPROPS_BIN)]))


def collect():
    for tool in ("nvcc", "ncu", "nvidia-smi"):
        if shutil.which(tool) is None:
            sys.exit(f"ERROR: {tool} not on PATH. Run 'source env/modules.sh' first.")
    smi = parse_smi_csv(run(["nvidia-smi", "--query-gpu=" + ",".join(SMI_FIELDS),
                             "--format=csv,noheader,nounits"]))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return {
        "recorded_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": platform.node(),
        "os": platform.platform(),
        "cuda_visible_devices": visible,
        "toolchain": {
            "nvcc": parse_nvcc_version(run(["nvcc", "--version"])),
            "nvcc_path": shutil.which("nvcc"),
            "ncu": parse_ncu_version(run(["ncu", "--version"])),
            "ncu_path": shutil.which("ncu"),
            "python": platform.python_version(),
            "nvcc_flags": "-O3 -arch=sm_75",
        },
        "nvidia_smi": smi,
        "device": build_devprops(),
    }


def main():
    if sys.version_info < (3, 10):
        sys.exit(f"ERROR: Python {platform.python_version()} is too old; the project venv is not active. "
                 "Run 'source env/modules.sh' (after 'bash env/setup_venv.sh').")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--print", action="store_true", help="print the record, do not write the file")
    ap.add_argument("--out", type=Path, default=OUT, help=f"output JSON (default: {OUT.relative_to(ROOT)})")
    args = ap.parse_args()

    rec = collect()
    if args.print:
        print(json.dumps(rec, indent=2))
        return
    spec = json.loads(args.out.read_text()) if args.out.exists() else {}
    spec.update(rec)  # keys owned by other steps (e.g. "ceilings") survive
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(spec, indent=2) + "\n")
    d, t = rec["device"], rec["toolchain"]
    print(f"wrote {args.out}")
    print(f"  {d['name']} cc {d['compute_capability']}, {d['sm_count']} SMs, L2 {d['l2_bytes']} B, "
          f"{d['theoretical_dram_bw_gbs']} GB/s theoretical")
    print(f"  nvcc {t['nvcc']}, ncu {t['ncu']}, python {t['python']}, driver {rec['nvidia_smi'][0]['driver_version']}")


if __name__ == "__main__":
    main()
