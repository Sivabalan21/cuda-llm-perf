"""Host-only C++ tests of the CPU reference code (no GPU needed)."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("src", ["test_primes_host.cpp"])
def test_cpp_reference(src, tmp_path):
    cxx = shutil.which("g++")
    if cxx is None:
        pytest.skip("no g++")
    exe = tmp_path / "t"
    subprocess.run([cxx, "-std=c++11", "-O2", str(ROOT / "tests" / src), "-o", str(exe)], check=True)
    p = subprocess.run([str(exe)], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "all passed" in p.stdout
