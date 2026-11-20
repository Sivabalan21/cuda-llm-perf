"""Tests for harness/run_sweep.py and harness/build_dataset.py (no GPU: synthetic records)."""
import json
import shutil
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
import build_dataset as bd  # noqa: E402
import run_sweep as rs  # noqa: E402


def test_configs_cover_sizes_and_valid_blocks_reproducibly():
    c1 = rs.configs(["vec_div", "sgemm_tiled"], seed=7)
    c2 = rs.configs(["vec_div", "sgemm_tiled"], seed=7)
    assert c1 == c2 and c1 != sorted(c1)                 # same order for a seed, actually shuffled
    vec = [c for c in c1 if c[0] == "vec_div"]
    sg = [c for c in c1 if c[0] == "sgemm_tiled"]
    assert len(vec) == 6 * 5 and len(sg) == 6 * 3          # sgemm_tiled: valid_blocks 64/256/1024
    assert {b for _, _, b in sg} == {64, 256, 1024}


def test_done_keys_skips_truncated_lines(tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text(json.dumps({"kernel": "a", "n": 1, "block": 64}) + "\n" + '{"kernel": "b", "n"')
    assert rs.done_keys(p) == {("a", 1, 64)}


def test_done_keys_redo(tmp_path):
    p = tmp_path / "t.jsonl"
    recs = [{"kernel": "a", "n": 1, "block": 64, "status": "wrong"},
            {"kernel": "b", "n": 1, "block": 64, "status": "ok"},
            {"kernel": "c", "n": 1, "block": 64, "status": "wrong"},
            {"kernel": "c", "n": 1, "block": 64, "status": "ok"}]        # re-measured: last record wins
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert rs.done_keys(p, {"wrong"}) == {("b", 1, 64), ("c", 1, 64)}
    assert rs.done_keys(p) == {("a", 1, 64), ("b", 1, 64), ("c", 1, 64)}


def test_label_of():
    cold = {"mode": "cold", "cv": 0.2}
    bat = {"mode": "batched", "cv": 0.01}
    assert rs.label_of([cold]) is cold and rs.label_of([cold, bat]) is bat


def test_eval_formula_whitelist():
    assert bd.eval_formula("12*n", 10) == 120
    assert bd.eval_formula("4*n**2 + 16*n", 2) == 48
    assert bd.eval_formula("n/16 + n/8 + 11*n/log(n)", 100) == pytest.approx(100 / 16 + 100 / 8 + 1100 / 4.60517, rel=1e-4)
    with pytest.raises(ValueError):
        bd.eval_formula("n*m", 3)


def _timing_rec(kernel, n, block, label, cv=0.01, mode="cold", status="ok"):
    rows = [{"mode": "cold", "median_us": label if mode == "cold" else 6.0, "cv": cv, "iqr_us": 0.1,
             "grid": 4096, "correct": True}]
    if mode == "batched":
        rows.append({"mode": "batched", "median_us": label, "cv": cv, "batch": 300, "grid": 4096, "correct": True})
    return {"kernel": kernel, "n": n, "block": block, "status": status, "label_us": label, "label_cv": cv,
            "label_mode": mode, "grid": 4096, "rows": rows, "attempts": 1, "other_procs": [],
            "smi_before": {"clocks.sm": "1350", "temperature.gpu": "50"},
            "smi_after": {"clocks.sm": "1350", "temperature.gpu": "52"}}


def test_build_joins_everything():
    run = f"_test_{uuid.uuid4().hex[:8]}"
    d = ROOT / "data" / "raw" / "sweep" / run
    d.mkdir(parents=True)
    try:
        t = [_timing_rec("vec_div", 65536, 256, 3.1, mode="batched"),
             _timing_rec("vec_div", 16777216, 256, 365.0),
             _timing_rec("vec_div", 16777216, 256, 366.0),           # resumed duplicate: last one wins
             _timing_rec("vec_div", 1048576, 64, 30.0, cv=0.09, status="unstable")]
        (d / "timing.jsonl").write_text("".join(json.dumps(r) + "\n" for r in t) + '{"broken')
        ncu = [{"kernel": "vec_div", "n": 16777216, "block": 256, "status": "ok",
                "kernel_name": "vecGPU(const float *, const float *, float *, int)", "ncu_time_ns": 360000.0,
                "fp32_flops": 0.0, "dram_bytes": 2.0e8, "regs_per_thread": 16.0}]
        (d / "ncu.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ncu))
        df = bd.build(run)
        assert len(df) == 3
        big = df[(df.n == 16777216)].iloc[0]
        assert big.label_us == 366.0 and big.ncu_status == "ok" and big.function_key == "vecGPU"
        assert big.regs_alloc == big.regs_alloc and big.regs_alloc >= 16      # static join worked (not NaN)
        assert big.oracle_dram_bytes == 12 * 16777216 and big.group == "vectors"
        assert big.blocks_per_sm == 4 and big.waves_calc == pytest.approx(4096 / (68 * 4))
        small = df[(df.n == 65536)].iloc[0]
        assert small.label_mode == "batched" and small.cold_us == 6.0 and small.function_key == "vecGPU"
        qc = bd.qc_report(df, run)
        assert "status: {'ok': 2, 'unstable': 1}" in qc and "batched labels: 1" in qc
        assert "ncu time / event label (cold labels): median 0.984" in qc
    finally:
        shutil.rmtree(d)
