# Source this on a CIMS cuda machine before building or running anything:
#     source env/modules.sh
# Loads the toolchain used for every result in this project and sets the
# environment the harness expects.

module purge 2>/dev/null
module load cuda-12.6      # nvcc 12.6.85, ncu 2024.3.2 (verified on cuda2, 2026-11-20)
module load python-3.12    # system python3 is 3.9; the project needs >= 3.10

# Measurement GPU: cuda2 device 0 only.
export CUDA_VISIBLE_DEVICES=0

# ncu keeps an inter-process lock file in $TMPDIR. /tmp/nsight-compute-lock on
# cuda2 belongs to another user, so use a private node-local TMPDIR.
export TMPDIR="/tmp/${USER}"
mkdir -p "$TMPDIR" && chmod 700 "$TMPDIR"

# Keep pip's download cache off the 4 GB home quota.
export PIP_CACHE_DIR="$TMPDIR/pip-cache"

# Activate the project venv if it exists (created by env/setup_venv.sh).
_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$_root/.venv/bin/activate" ]]; then
  source "$_root/.venv/bin/activate"
fi
unset _root
