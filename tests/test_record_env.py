import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "env"))
import record_env as r  # noqa: E402

NVCC = """nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2024 NVIDIA Corporation
Built on Tue_Oct_29_23:50:19_PDT_2024
Cuda compilation tools, release 12.6, V12.6.85
Build cuda_12.6.r12.6/compiler.35059454_0
"""

NCU = """NVIDIA (R) Nsight Compute Command Line Profiler
Copyright (c) 2018-2024 NVIDIA Corporation
Version 2024.3.2.0 (build 34861637) (public-release)
"""

SMI = """0, NVIDIA GeForce RTX 2080 Ti, 00000000:83:00.0, 595.104.02, 90.02.0B.00.0E, 11264, 2160, 7000, 260.00
1, NVIDIA GeForce RTX 2080 Ti, 00000000:84:00.0, 595.104.02, 90.02.0B.00.0E, 11264, 2160, 7000, 260.00
"""


def test_nvcc_version():
    assert r.parse_nvcc_version(NVCC) == "12.6.85"


def test_ncu_version():
    assert r.parse_ncu_version(NCU) == "2024.3.2.0"


def test_bad_version_raises():
    with pytest.raises(ValueError):
        r.parse_nvcc_version("garbage")
    with pytest.raises(ValueError):
        r.parse_ncu_version("garbage")


def test_smi_csv():
    rows = r.parse_smi_csv(SMI)
    assert len(rows) == 2
    assert rows[0]["name"] == "NVIDIA GeForce RTX 2080 Ti"
    assert rows[0]["driver_version"] == "595.104.02"
    assert rows[1]["pci.bus_id"] == "00000000:84:00.0"


def test_smi_csv_wrong_field_count():
    with pytest.raises(ValueError):
        r.parse_smi_csv("0, only two")
