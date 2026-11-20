#!/usr/bin/env python3
"""Build benchmark programs: kernels/{novel,public}/<name>/k.cu -> build/kernels/<name>.

Every program is compiled with the project flags (nvcc -O3 -arch=sm_75) plus
-Xptxas -v; the ptxas resource report (registers, shared memory, spills) is
saved next to the binary as build/kernels/<name>.ptxas.txt for static features.

    source env/modules.sh
    python harness/build.py                 # build all kernels in kernels/novel/ and kernels/public/
    python harness/build.py vec_div jacobi_warp
    python harness/build.py --list
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KDIR = ROOT / "kernels" / "novel"          # own kernels (coursework, variants, new)
SUITE_DIRS = [KDIR, ROOT / "kernels" / "public"]  # public = HeCBench / cuda-samples / PolyBench extracts
BDIR = ROOT / "build" / "kernels"
NVCC_FLAGS = ["-O3", "-arch=sm_75", "-Xptxas", "-v"]
HEADERS = [ROOT / "harness" / h for h in ("timing.cuh", "stats.h", "bench_util.cuh")]


def kernel_names():
    names = [p.parent.name for d in SUITE_DIRS for p in d.glob("*/k.cu")]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise RuntimeError(f"duplicate kernel names across suites: {sorted(dup)}")
    return sorted(names)


def kernel_dir(name):
    for d in SUITE_DIRS:
        if (d / name / "k.cu").exists():
            return d / name
    raise FileNotFoundError(f"no kernel named {name}")


def binary(name):
    return BDIR / name


def build(name, force=False):
    """Compile one kernel program; returns the binary path. Raises on compile error."""
    kdir = kernel_dir(name)
    src = kdir / "k.cu"
    out = binary(name)
    deps = [src, *HEADERS, *sorted((kdir.parent / "common").glob("*.h"))]
    if not force and out.exists() and all(out.stat().st_mtime >= d.stat().st_mtime for d in deps):
        return out
    BDIR.mkdir(parents=True, exist_ok=True)
    cmd = ["nvcc", *NVCC_FLAGS, "-I", str(ROOT / "harness"), str(src), "-o", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    (BDIR / f"{name}.ptxas.txt").write_text(p.stdout + p.stderr)
    if p.returncode != 0:
        raise RuntimeError(f"nvcc failed for {name}:\n{p.stderr}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="kernel names (default: all)")
    ap.add_argument("--force", action="store_true", help="rebuild even if up to date")
    ap.add_argument("--list", action="store_true", help="list kernel names and exit")
    args = ap.parse_args(argv)
    if args.list:
        print("\n".join(kernel_names()))
        return 0
    failed = []
    for n in args.names or kernel_names():
        try:
            build(n, args.force)
            print(f"built {n}")
        except (RuntimeError, FileNotFoundError) as e:
            print(f"FAILED {n}: {e}", file=sys.stderr)
            failed.append(n)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
