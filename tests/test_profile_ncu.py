"""Tests for harness/profile_ncu.py.

The parser tests use the REAL raw CSV captured on cuda2 on day one
(logs/day1/day1_cuda2.log, kernel a[i] = a[i]*2 + 1, n = 2^24, block 256).
The GPU test profiles build/smoke_vecadd with ncu (skipped without ncu + GPU).
"""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
import profile_ncu as pn  # noqa: E402

N = 1 << 24


def day1_csv():
    lines = (ROOT / "logs" / "day1" / "day1_cuda2.log").read_text(encoding="utf-8").splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith('"ID"'))
    return "\n".join(lines[start:start + 3])


def test_to_number():
    assert pn.to_number("1,635,000") == 1635000
    assert pn.to_number("83.78") == 83.78
    assert pn.to_number("") is None and pn.to_number("n/a") is None
    assert pn.to_number("132.98", "Mbyte") == pytest.approx(132.98e6)
    assert pn.to_number("245.28", "us") == pytest.approx(245280)
    assert pn.to_number("32.768", "Kbyte/block") == pytest.approx(32768)   # ncu auto-scaled smem (step 7 bug)
    assert pn.to_number("4,224", "byte/block") == 4224
    assert pn.to_number("16", "register/thread") == 16


def test_parse_day1_csv():
    rows = pn.parse_raw_csv("==PROF== noise\n{\"json\": 1}\n" + day1_csv())
    assert len(rows) == 1
    f = pn.features(rows[0])
    assert f["kernel_name"] == "k(float *, int)"
    assert f["ncu_time_ns"] == 245280
    assert f["fp32_flops"] == 2 * N            # one FFMA per element, counted as 2 FLOPs
    assert f["fp64_flops"] == 0
    assert f["int_inst"] == 3 * N
    assert f["dram_read_bytes"] == 67131072     # ~4N
    assert f["dram_write_bytes"] == 65869376    # ~4N minus dirty lines left in L2
    assert f["dram_bytes"] == 67131072 + 65869376
    assert f["arith_intensity"] == pytest.approx(2 * N / (67131072 + 65869376))
    assert f["regs_per_thread"] == 16
    assert f["block_size"] == 256 and f["grid_size"] == 65536
    assert f["waves_per_sm"] == pytest.approx(240.94)
    assert f["theoretical_occupancy_pct"] == 100
    assert f["achieved_occupancy_pct"] == pytest.approx(83.25)
    assert f["sm_clock_hz"] == pytest.approx(1344639739.46)
    assert f["occ_limit_warps"] == 4


def test_parse_errors():
    with pytest.raises(ValueError):
        pn.parse_raw_csv("no csv here")
    with pytest.raises(ValueError):
        pn.parse_raw_csv('"ID","A"\n"","x"\n"0"')


def test_cmd_has_required_flags():
    cmd = pn.ncu_profile_cmd(["./app", "--n", "4"], "^k$", "/tmp/r.ncu-rep")
    s = " ".join(cmd)
    for flag in ("--clock-control base", "--cache-control all", "--launch-count 1", "regex:^k$"):
        assert flag in s
    assert cmd[-3:] == ["./app", "--n", "4"]
    assert ",".join(pn.METRICS) in cmd


def _has_ncu_gpu():
    return all(shutil.which(t) for t in ("ncu", "nvcc", "nvidia-smi")) and \
        subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _has_ncu_gpu(), reason="needs ncu, nvcc and an NVIDIA GPU")
def test_profile_vecadd_gpu(tmp_path):
    import smoke_timing
    smoke_timing.build()
    feats = pn.profile([str(smoke_timing.BIN), "--n", str(N), "--reps", "1", "--warmup", "0"],
                       "^vecadd$", "test_vecadd", out_dir=tmp_path)
    assert len(feats) == 1
    f = feats[0]
    assert f["fp32_flops"] == N                                  # one FADD per element
    assert f["dram_read_bytes"] == pytest.approx(8 * N, rel=0.02)
    assert f["dram_write_bytes"] == pytest.approx(4 * N, rel=0.05)
    assert f["ncu_time_ns"] > 0
