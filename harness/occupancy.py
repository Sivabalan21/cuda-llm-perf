"""Theoretical occupancy and waves for the RTX 2080 Ti (Turing, sm_75).

Follows the CUDA occupancy calculator rules for compute capability 7.5:
  max 1024 threads (32 warps) and 16 blocks per SM, 65536 registers per SM,
  registers allocated per warp in units of 256, warps allocated in groups of 4,
  shared memory up to 64 KB per SM in 256-byte units.
Validated against ncu launch statistics (launch__occupancy_limit_*) in step 7.
Pure Python, no GPU needed.
"""
import math
from dataclasses import dataclass

SM_COUNT = 68
MAX_THREADS_PER_SM = 1024
MAX_WARPS_PER_SM = 32
MAX_BLOCKS_PER_SM = 16
REGS_PER_SM = 65536
REG_ALLOC_UNIT = 256      # registers, per warp
WARP_ALLOC_GRAN = 4
MAX_REGS_PER_THREAD = 255
SMEM_PER_SM = 65536
SMEM_ALLOC_UNIT = 256
WARP_SIZE = 32
MIN_REGS_PER_THREAD = 16  # observed on cuda2 (step 7): ptxas 8-14 registers -> ncu reports 16 allocated


def allocated_regs(ptxas_regs):
    """Registers actually allocated per thread for a ptxas count (Turing allocates at least 16)."""
    return max(int(ptxas_regs), MIN_REGS_PER_THREAD) if ptxas_regs else MIN_REGS_PER_THREAD


@dataclass
class Occupancy:
    blocks_per_sm: int
    limit_warps: int
    limit_regs: int
    limit_smem: int
    limit_blocks: int
    active_warps: int
    occupancy: float        # active warps / max warps (theoretical)


def occupancy(block_threads, regs_per_thread, smem_per_block=0):
    """Theoretical blocks per SM for one kernel launch configuration."""
    if not 1 <= block_threads <= 1024:
        raise ValueError("block_threads must be in [1, 1024]")
    warps = math.ceil(block_threads / WARP_SIZE)
    lim_warps = MAX_WARPS_PER_SM // warps
    lim_blocks = MAX_BLOCKS_PER_SM
    if regs_per_thread <= 0:
        lim_regs = MAX_BLOCKS_PER_SM
    elif regs_per_thread > MAX_REGS_PER_THREAD:
        lim_regs = 0
    else:
        regs_per_warp = math.ceil(regs_per_thread * WARP_SIZE / REG_ALLOC_UNIT) * REG_ALLOC_UNIT
        warps_by_regs = (REGS_PER_SM // regs_per_warp) // WARP_ALLOC_GRAN * WARP_ALLOC_GRAN
        lim_regs = warps_by_regs // warps
    if smem_per_block <= 0:
        lim_smem = MAX_BLOCKS_PER_SM
    else:
        smem = math.ceil(smem_per_block / SMEM_ALLOC_UNIT) * SMEM_ALLOC_UNIT
        lim_smem = SMEM_PER_SM // smem
    b = max(0, min(lim_warps, lim_blocks, lim_regs, lim_smem))
    return Occupancy(b, lim_warps, lim_regs, lim_smem, lim_blocks, b * warps, b * warps / MAX_WARPS_PER_SM)


def waves(grid_blocks, blocks_per_sm, sm_count=SM_COUNT):
    """Number of waves = grid / (SMs x resident blocks per SM) (fractional, like ncu)."""
    if blocks_per_sm <= 0:
        return math.inf
    return grid_blocks / (sm_count * blocks_per_sm)
