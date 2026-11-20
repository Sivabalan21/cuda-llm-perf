"""Checks for kernels/novel/: metadata is complete and valid (no GPU), and every
kernel builds and matches its CPU reference at its smallest size (GPU only)."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
import build as B  # noqa: E402
import check_kernels as C  # noqa: E402

REQUIRED = ["name", "group", "origin", "source", "kernel_function", "n_meaning", "launch", "check_sizes",
            "access_pattern", "uses_shared", "uses_atomics", "divergence", "precision", "bound_expected"]
ALLOWED = {
    "origin": {"hecbench", "own_coursework", "own_variant", "own_new", "obfuscated", "public"},
    "access_pattern": {"coalesced", "strided", "irregular", "scattered", "tiled_shared", "random"},
    "uses_atomics": {"none", "shared", "global"},
    "divergence": {"none", "low", "moderate", "high"},
    "precision": {"fp32", "fp64", "int", "mixed"},
}
NAMES = B.kernel_names()


def test_expected_kernels_present():
    assert {"vec_div", "vec_fdividef", "vec_mul", "vec_div_1pt", "jacobi_warp", "jacobi_thread",
            "sieve_shared", "sieve_global", "count_chars", "write_chars"} <= set(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_meta(name):
    m = yaml.safe_load((B.KDIR / name / "meta.yaml").read_text())
    for k in REQUIRED:
        assert k in m, f"{name}: missing {k}"
    assert m["name"] == name
    for k, allowed in ALLOWED.items():
        assert m[k] in allowed, f"{name}: {k}={m[k]!r}"
    assert len(m["check_sizes"]) == 3 and m["check_sizes"] == sorted(m["check_sizes"])
    src = (B.KDIR / name / "k.cu").read_text()
    assert f"__global__ void {m['kernel_function']}(" in src, f"{name}: kernel_function not in k.cu"


def test_coursework_files_untouched():
    """The original assignment files must stay as they are."""
    out = subprocess.run(["git", "status", "--porcelain", "kernels/own_coursework"], cwd=ROOT,
                         capture_output=True, text=True).stdout
    assert out.strip() == ""


def _has_gpu():
    return shutil.which("nvcc") and shutil.which("nvidia-smi") and \
        subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _has_gpu(), reason="needs nvcc and an NVIDIA GPU")
def test_all_kernels_correct_quick():
    assert C.main(["--quick", "--no-log"]) == 0
