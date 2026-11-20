#!/usr/bin/env bash
# Unattended measurement run on cuda2: timing pass, then ncu pass, then dataset + QC.
# Resumable: re-running the same command continues where it stopped.
#
# Usage (from the repo root, survives logout):
#   nohup bash harness/overnight.sh sweep1 > logs/step8/overnight_sweep1.log 2>&1 &
#   tail -f logs/step8/overnight_sweep1.log          # watch (Ctrl-C stops watching, not the run)
# For the repeat sweep (timing only, for drift), add "timing-only":
#   nohup bash harness/overnight.sh sweep2 timing-only > logs/step8/overnight_sweep2.log 2>&1 &
set -u
if [[ "${1:-}" == "" || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then sed -n '2,10p' "$0"; exit 0; fi
RUN="$1"; MODE="${2:-full}"
cd "$(dirname "$0")/.."
source env/modules.sh
mkdir -p logs/step8
echo "=== $(date) overnight $RUN ($MODE) on $(hostname)"
nvidia-smi
python harness/run_sweep.py --run "$RUN" --pass timing
if [[ "$MODE" != "timing-only" ]]; then
  python harness/run_sweep.py --run "$RUN" --pass ncu
  python harness/build_dataset.py --run "$RUN"
fi
nvidia-smi
echo "=== $(date) done $RUN"
