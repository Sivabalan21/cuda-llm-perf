"""Tests for harness/ceilings/run_ceilings.py selection and sanity logic (no GPU needed)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness" / "ceilings"))
import run_ceilings as rc  # noqa: E402


def row(kernel, block=256, gbs=0.0, gflops=0.0, mode="cold", cv=0.01, median_us=100.0):
    return {"kernel": kernel, "block": block, "gbs": gbs, "gflops": gflops, "mode": mode, "cv": cv,
            "median_us": median_us}


ROWS = [
    row("stream_copy", 256, gbs=540), row("stream_copy", 1024, gbs=545),
    row("stream_scale", 256, gbs=538), row("stream_add", 256, gbs=550),
    row("stream_triad", 256, gbs=549), row("stream_triad", 1024, gbs=552),
    row("fma_f32", gflops=14000), row("fma_f64", gflops=440),
    row("empty", 32, mode="cold", median_us=4.0, cv=0.2), row("empty", 32, mode="batched", median_us=1.9),
]


def test_summarize_picks_best():
    c = rc.summarize(ROWS)
    assert c["dram_bw_gbs"] == 552
    assert c["dram_bw_kernel"] == "stream_triad (block 1024)"
    assert c["stream_gbs"]["stream_copy"] == 545
    assert c["fp32_gflops"] == 14000 and c["fp64_gflops"] == 440
    assert c["launch_overhead_cold_us"] == 4.0 and c["launch_overhead_batched_us"] == 1.9
    assert c["max_cv"] == 0.01  # the empty kernel's CV is ignored


def test_sanity_ok():
    assert rc.sanity(rc.summarize(ROWS), 616.0) == []


def test_sanity_flags_problems():
    bad = rc.summarize(ROWS)
    bad.update(dram_bw_gbs=200, fp32_gflops=30000, fp64_gflops=15000, max_cv=0.09)
    assert len(rc.sanity(bad, 616.0)) == 4
