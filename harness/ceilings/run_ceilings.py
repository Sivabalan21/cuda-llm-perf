#!/usr/bin/env python3
"""Step 4: measure empirical roofline ceilings and store them in data/hw_spec.json.

Two sets of ceilings, because the two passes run at different clocks:
  label_conditions : cudaEvent timing, no profiler, normal GPU boost
                     (use with runtime labels / predictions)
  ncu_base_clock   : ncu gpu__time_duration at --clock-control base, with
                     ncu-measured FLOPs and DRAM bytes (use with ncu features)

    source env/modules.sh
    python harness/ceilings/run_ceilings.py            # measure + write hw_spec.json
    python harness/ceilings/run_ceilings.py --no-ncu   # skip the ncu pass
"""
import argparse
import datetime as dt
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "harness"))
import profile_ncu  # noqa: E402

SRC = ROOT / "harness" / "ceilings" / "ceilings.cu"
BIN = ROOT / "build" / "ceilings"
SPEC = ROOT / "data" / "hw_spec.json"
LOG_DIR = ROOT / "logs" / "step4"
STREAM = ("stream_copy", "stream_scale", "stream_add", "stream_triad")


def build():
    BIN.parent.mkdir(parents=True, exist_ok=True)
    deps = [SRC, ROOT / "harness" / "timing.cuh", ROOT / "harness" / "stats.h"]
    if BIN.exists() and all(BIN.stat().st_mtime >= d.stat().st_mtime for d in deps):
        return
    subprocess.run(["nvcc", "-O3", "-arch=sm_75", "-I", str(ROOT / "harness"), str(SRC), "-o", str(BIN)], check=True)


def smi_snapshot():
    q = "index,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,power.draw"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, check=True).stdout.strip()
        return dict(zip(q.split(","), [v.strip() for v in out.split(",")]))
    except (OSError, subprocess.CalledProcessError):
        return {}


def summarize(rows):
    """Pick ceilings from the benchmark rows (label conditions)."""
    def best(name):
        cand = [r for r in rows if r["kernel"] == name and r["mode"] == "cold"]
        return max(cand, key=lambda r: r["gbs"] if name in STREAM else r["gflops"]) if cand else None

    stream = {k: best(k) for k in STREAM}
    bw_kernel = max(stream, key=lambda k: stream[k]["gbs"])
    f32, f64 = best("fma_f32"), best("fma_f64")
    empty = {r["mode"]: r for r in rows if r["kernel"] == "empty"}
    return {
        "dram_bw_gbs": stream[bw_kernel]["gbs"],
        "dram_bw_kernel": f"{bw_kernel} (block {stream[bw_kernel]['block']})",
        "stream_gbs": {k: round(v["gbs"], 2) for k, v in stream.items()},
        "fp32_gflops": f32["gflops"],
        "fp64_gflops": f64["gflops"],
        "launch_overhead_cold_us": empty["cold"]["median_us"] if "cold" in empty else None,
        "launch_overhead_batched_us": empty["batched"]["median_us"] if "batched" in empty else None,
        "max_cv": max(r["cv"] for r in rows if r["mode"] == "cold" and r["kernel"] != "empty"),
    }


def sanity(c, theo_bw_gbs):
    """Return a list of problems (empty = plausible)."""
    probs = []
    frac = c["dram_bw_gbs"] / theo_bw_gbs
    if not 0.6 <= frac <= 1.0:
        probs.append(f"bandwidth {c['dram_bw_gbs']:.0f} GB/s is {frac:.0%} of theoretical {theo_bw_gbs:.0f}")
    if not 5000 <= c["fp32_gflops"] <= 20000:
        probs.append(f"FP32 {c['fp32_gflops']:.0f} GFLOP/s outside the plausible 5-20 TFLOP/s for a 2080 Ti")
    ratio = c["fp64_gflops"] / c["fp32_gflops"]
    if not 1 / 48 <= ratio <= 1 / 20:
        probs.append(f"FP64/FP32 ratio {ratio:.4f} is not ~1/32 (Turing)")
    if c["max_cv"] >= 0.05:
        probs.append(f"a benchmark has CV {c['max_cv']:.3f} >= 5%")
    return probs


def ncu_pass():
    app = [str(BIN), "--reps", "1"]
    out = {}
    for k in ("stream_triad", "fma_f32", "fma_f64"):
        f = profile_ncu.profile(app, f"^{k}$", f"ceilings_{k}")[0]
        t = f["ncu_time_ns"]
        out[k] = {"ncu_time_ns": t, "sm_clock_hz": f["sm_clock_hz"], "fp32_flops": f["fp32_flops"],
                  "fp64_flops": f["fp64_flops"], "dram_bytes": f["dram_bytes"]}
    return {
        "dram_bw_gbs": out["stream_triad"]["dram_bytes"] / out["stream_triad"]["ncu_time_ns"],
        "fp32_gflops": out["fma_f32"]["fp32_flops"] / out["fma_f32"]["ncu_time_ns"],
        "fp64_gflops": out["fma_f64"]["fp64_flops"] / out["fma_f64"]["ncu_time_ns"],
        "sm_clock_hz": out["fma_f32"]["sm_clock_hz"],
        "kernels": out,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-ncu", action="store_true", help="skip the ncu base-clock pass")
    ap.add_argument("--no-write", action="store_true", help="do not modify data/hw_spec.json")
    args = ap.parse_args(argv)

    build()
    before = smi_snapshot()
    p = subprocess.run([str(BIN)], capture_output=True, text=True)
    after = smi_snapshot()
    rows = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
    if p.returncode != 0 or not rows:
        sys.exit(f"ceilings failed (exit {p.returncode}): {p.stderr.strip()}")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    host = platform.node().split(".")[0]
    (LOG_DIR / f"ceilings_{host}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    print(f"{'kernel':>13} {'block':>5} {'mode':>8} {'median_us':>10} {'CV':>7} {'GB/s':>8} {'GFLOP/s':>9}")
    for r in rows:
        print(f"{r['kernel']:>13} {r['block']:>5} {r['mode']:>8} {r['median_us']:>10.3f} {r['cv']:>7.4f} "
              f"{r['gbs']:>8.1f} {r['gflops']:>9.1f}")

    spec = json.loads(SPEC.read_text()) if SPEC.exists() else {}
    theo = spec.get("device", {}).get("theoretical_dram_bw_gbs", 616.0)
    label = summarize(rows)
    label["nvidia_smi_before"], label["nvidia_smi_after"] = before, after
    ceilings = {"measured_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                "source": "harness/ceilings/ceilings.cu", "label_conditions": label}
    if not args.no_ncu:
        ceilings["ncu_base_clock"] = ncu_pass()

    print("\nlabel conditions: BW %.1f GB/s (%s), FP32 %.0f GFLOP/s, FP64 %.1f GFLOP/s, launch %.2f us cold / %s us batched"
          % (label["dram_bw_gbs"], label["dram_bw_kernel"], label["fp32_gflops"], label["fp64_gflops"],
             label["launch_overhead_cold_us"], label["launch_overhead_batched_us"]))
    if "ncu_base_clock" in ceilings:
        n = ceilings["ncu_base_clock"]
        print("ncu base clock  : BW %.1f GB/s, FP32 %.0f GFLOP/s, FP64 %.1f GFLOP/s at %.0f MHz"
              % (n["dram_bw_gbs"], n["fp32_gflops"], n["fp64_gflops"], n["sm_clock_hz"] / 1e6))
    print(f"nvidia-smi before: {before}\nnvidia-smi after : {after}")

    probs = sanity(label, theo)
    if not args.no_write:
        spec["ceilings"] = ceilings
        SPEC.write_text(json.dumps(spec, indent=2) + "\n")
        print(f"wrote ceilings to {SPEC.relative_to(ROOT)}")
    print("SANITY OK" if not probs else "SANITY PROBLEMS:\n  " + "\n  ".join(probs))
    return 0 if not probs else 1


if __name__ == "__main__":
    sys.exit(main())
