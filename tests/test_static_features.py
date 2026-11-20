"""Tests for harness/static_features.py and harness/occupancy.py (no GPU needed)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
import occupancy as occ  # noqa: E402
import static_features as sf  # noqa: E402


@pytest.mark.parametrize("text,key", [
    ("void sgemm_tiled<16>(float const*, float const*, float*, int)", "sgemm_tiled<16>"),
    ("sgemm_tiled<16>(const float *, const float *, float *, int)", "sgemm_tiled<16>"),   # ncu style
    ("vecGPU(const float *, const float *, float *, int)", "vecGPU"),
    ("void vecGPU(float const*, float const*, float*, int)", "vecGPU"),
    ("void reduce6<int, 256u, true>(int*, int*, unsigned int)", "reduce6<int,256,1>"),
    ("reduce6<int, (unsigned int)256, (bool)1>(int *, int *, unsigned int)", "reduce6<int,256,1>"),
    ("reduce6<int, 64U, 0>(int *, int *, unsigned int)", "reduce6<int,64,0>"),
    ("void reduce6<int, 64u, false>(int*, int*, unsigned int)", "reduce6<int,64,0>"),
    ("void laplace3d<32, 8>(int, int, int, float const*, float*)", "laplace3d<32,8>"),
    ("k(float *, int)", "k"),
])
def test_function_key(text, key):
    assert sf.function_key(text) == key


PTXAS = """ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z1kPfi' for 'sm_75'
ptxas info    : Function properties for _Z1kPfi
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 8 registers, used 0 barriers, 364 bytes cmem[0]
ptxas info    : Compiling entry function '_Z11sgemm_tiledILi16EEvPKfS1_Pfi' for 'sm_75'
ptxas info    : Function properties for _Z11sgemm_tiledILi16EEvPKfS1_Pfi
    8 bytes stack frame, 12 bytes spill stores, 16 bytes spill loads
ptxas info    : Used 40 registers, used 1 barriers, 2048 bytes smem, 376 bytes cmem[0]
"""


def test_parse_ptxas():
    d = sf.parse_ptxas(PTXAS)
    assert d["_Z1kPfi"] == {"regs": 8, "smem_static": 0, "cmem0": 364, "stack": 0, "spill_stores": 0,
                            "spill_loads": 0, "barriers": 0}
    t = d["_Z11sgemm_tiledILi16EEvPKfS1_Pfi"]
    assert (t["regs"], t["smem_static"], t["barriers"], t["stack"], t["spill_stores"], t["spill_loads"]) == \
        (40, 2048, 1, 8, 12, 16)


SASS = """
Fatbin elf code:
================
arch = sm_75
code version = [1,7]
host = linux
compile_size = 64bit

	code for sm_75
		Function : _Z1kPfi
	.headerflags	@"EF_CUDA_SM75 EF_CUDA_PTX_SM(EF_CUDA_SM75)"
        /*0000*/                   MOV R1, c[0x0][0x28] ;                     /* 0x00000a0000017a02 */
        /*0010*/                   S2R R0, SR_CTAID.X ;                       /* 0x0000000000007919 */
        /*0020*/                   IMAD R0, R0, c[0x0][0x0], R3 ;             /* 0x0000000000007a24 */
        /*0030*/                   ISETP.GE.AND P0, PT, R0, c[0x0][0x168], PT ; /* 0x00005a0000007a0c */
        /*0040*/               @P0 EXIT ;                                     /* 0x000000000000094d */
        /*0050*/                   LDG.E.SYS R2, [R2] ;                       /* 0x0000000002027381 */
        /*0060*/                   FFMA R5, R2, 2, 1 ;                        /* 0x4000000002057423 */
        /*0070*/              @!P1 MUFU.RCP R6, R5 ;                          /* 0x0000000005067308 */
        /*0080*/                   STG.E.SYS [R2], R5 ;                       /* 0x0000000502007386 */
        /*0090*/                   EXIT ;                                     /* 0x000000000000794d */
        /*00a0*/                   BRA 0xa0;                                  /* 0xfffffff000007947 */
		..........
"""


def test_parse_sass_and_families():
    d = sf.parse_sass(SASS)
    c = d["_Z1kPfi"]
    assert c == {"MOV": 1, "S2R": 1, "IMAD": 1, "ISETP": 1, "EXIT": 2, "LDG": 1, "FFMA": 1, "MUFU": 1, "STG": 1,
                 "BRA": 1}
    f = sf.families(c)
    assert f["sass_total"] == 11
    assert f["sass_fp32"] == 1 and f["sass_sfu"] == 1 and f["sass_ld_global"] == 1 and f["sass_st_global"] == 1
    assert f["sass_int"] == 2 and f["sass_control"] == 3 and f["sass_move"] == 2 and f["sass_other"] == 0


def test_families_are_disjoint():
    seen = {}
    for fam, ops in sf.FAMILIES.items():
        for op in ops:
            assert op not in seen, f"{op} in {seen.get(op)} and {fam}"
            seen[op] = fam


def test_occupancy_matches_day1_ncu():
    # day-1 ncu: block 256, 16 regs, no smem -> limits blocks 16, regs 16, smem 16, warps 4; waves 240.94
    o = occ.occupancy(256, 16, 0)
    assert (o.limit_blocks, o.limit_regs, o.limit_smem, o.limit_warps, o.blocks_per_sm) == (16, 16, 16, 4, 4)
    assert o.occupancy == 1.0
    assert occ.waves(65536, o.blocks_per_sm) == pytest.approx(240.94, abs=0.01)


def test_occupancy_limits():
    o = occ.occupancy(1024, 32)                                # 1024 threads = 32 warps: warp limit 1 block
    assert (o.blocks_per_sm, o.limit_warps, o.limit_regs) == (1, 1, 2)
    assert occ.occupancy(1024, 64).blocks_per_sm == 1          # 64 regs x 1024 threads = all registers
    assert occ.occupancy(1024, 65).blocks_per_sm == 0          # too many registers for a 1024-thread block
    assert occ.occupancy(256, 0, 48 * 1024).blocks_per_sm == 1  # 48 KB smem -> one block per SM
    assert occ.occupancy(64, 0).blocks_per_sm == 16            # block limit
    assert occ.occupancy(128, 128).limit_regs == 4             # 128 regs: 4096/warp -> 16 warps -> 4 blocks of 4


def test_allocated_regs():
    assert [occ.allocated_regs(r) for r in (8, 10, 14, 16, 17, 40)] == [16, 16, 16, 16, 17, 40]


def test_occupancy_step7_mismatches_resolved():
    # cuda2 step 7: sieve_shared (32768 B smem, block 64) -> ncu 2 blocks/SM;
    # transpose_tiled (4224 B smem, block 64) -> ncu 15 blocks/SM
    assert occ.occupancy(64, 16, 32768).blocks_per_sm == 2
    assert occ.occupancy(64, 16, 4224).blocks_per_sm == 15
