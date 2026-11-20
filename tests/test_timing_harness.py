"""Tests for the timing harness.

- test_stats_cpp: compiles tests/test_stats.cpp (host-only) and runs it. Needs g++ or nvcc.
- test_label_selection / test_check_*: logic of harness/smoke_timing.py, no GPU needed.
- test_vecadd_smoke_gpu: the step-2 criterion on a real GPU. Skipped without nvcc + GPU.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
import smoke_timing as st  # noqa: E402


def _has_gpu():
    if shutil.which("nvcc") is None or shutil.which("nvidia-smi") is None:
        return False
    return subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0


def test_stats_cpp(tmp_path):
    cxx = shutil.which("g++") or shutil.which("nvcc")
    if cxx is None:
        pytest.skip("no C++ compiler")
    exe = tmp_path / "test_stats"
    flags = ["-std=c++14"] if cxx.endswith(("g++", "g++.exe")) else []
    subprocess.run([cxx, *flags, "-O2", str(ROOT / "tests" / "test_stats.cpp"), "-o", str(exe)], check=True)
    p = subprocess.run([str(exe)], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "all passed" in p.stdout


def _row(mode, cv, correct=True):
    return {"mode": mode, "cv": cv, "correct": correct}


def test_label_selection():
    cold, bat = _row("cold", 0.2), _row("batched", 0.01)
    assert st.pick_label([cold]) is cold
    assert st.pick_label([cold, bat]) is bat


def test_check_pass_and_fail():
    assert st.check({1: [_row("cold", 0.01)]}) == []
    assert st.check({1: [_row("cold", 0.30), _row("batched", 0.01)]}) == []  # noisy cold, good batched
    assert len(st.check({1: [_row("cold", 0.08)]})) == 1
    assert len(st.check({1: [_row("cold", 0.01, correct=False)]})) == 1


@pytest.mark.skipif(not _has_gpu(), reason="needs nvcc and an NVIDIA GPU")
def test_vecadd_smoke_gpu():
    assert st.main(["--no-log"]) == 0
