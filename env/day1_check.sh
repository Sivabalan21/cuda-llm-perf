#!/usr/bin/env bash
# First-day verification on a CIMS cuda machine: toolchain, profiler permissions, metric
# names and a smoke kernel, before any measurement.
#
# Usage:  bash day1_check.sh [CUDA_MODULE]
#   CUDA_MODULE  optional module name to `module load` (e.g. cuda-12.6).
#                If omitted, whatever nvcc/ncu is already on PATH is used.
#   bash day1_check.sh --help
#
# Writes everything to ./day1_<hostname>.log (and to the terminal).
# Never aborts on a failing command: every failure is part of the result.

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,11p' "$0"; exit 0
fi

MOD="${1:-}"
LOG="day1_$(hostname -s).log"
# ncu creates its inter-process lock file at $TMPDIR/nsight-compute-lock.
# /tmp/nsight-compute-lock on shared machines may belong to another user
# (InterprocessLockFailed), so use a private, node-local TMPDIR.
export TMPDIR="/tmp/${USER}"
mkdir -p "$TMPDIR" && chmod 700 "$TMPDIR"
WORK="$(mktemp -d "$TMPDIR/day1.XXXXXX")"
export CUDA_VISIBLE_DEVICES=0   # measurement device only

exec > >(tee "$LOG") 2>&1

run() { echo; echo "\$ $*"; eval "$@"; echo "[exit=$?]"; }
sec() { echo; echo "==================== $* ===================="; }

sec "HOST"
run 'hostname; date; uname -r; cat /etc/redhat-release 2>/dev/null'

sec "GPU"
run nvidia-smi
run 'nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total,clocks.sm,clocks.max.sm,clocks.mem,temperature.gpu,utilization.gpu --format=csv'

sec "MODULES"
run 'module avail cuda 2>&1 | tr " " "\n" | grep -i cuda'
run 'module avail 2>&1 | tr " " "\n" | grep -iE "nsight|ncu"'
if [[ -n "$MOD" ]]; then run "module load $MOD"; fi
run 'module list 2>&1'

sec "TOOLCHAIN"
run 'which nvcc ncu nsys'
run 'nvcc --version'
run 'ncu --version'
run 'ls -d /usr/local/cuda*/ /usr/local/cuda*/nsight-compute* /opt/nvidia/nsight-compute* 2>/dev/null'
run 'ncu --help | grep -A4 -- "--clock-control"'
run 'ncu --help | grep -A4 -- "--cache-control"'
run 'ncu --list-sets'

sec "METRIC NAMES (from ncu --query-metrics)"
run 'ncu --query-metrics 2>&1 | grep -E "^(dram__bytes|smsp__sass_thread_inst_executed_op_(f|d)(add|mul|fma)|smsp__sass_thread_inst_executed_op_integer|sm__warps_active|sm__maximum_warps|gpu__time_duration|sm__cycles_elapsed|smsp__cycles_elapsed|sm__throughput|gpu__compute_memory_throughput|launch__)"'
run 'ncu --query-metrics --query-metrics-mode all 2>&1 | grep -E "maximum_warps|warps_active.avg.pct_of_peak_sustained_active"'
run 'ncu --query-metrics-mode suffix --metrics dram__bytes_read,dram__bytes_write 2>&1 | head -20'

sec "PROFILING PERMISSION"
run 'grep RmProfilingAdminOnly /proc/driver/nvidia/params'
run 'ls -l /dev/nvidia-caps 2>/dev/null; ls -l /dev/nvidia*'
run 'id'
run 'ls -l /tmp/nsight-compute-lock 2>&1; echo "TMPDIR=$TMPDIR"'

sec "SMOKE KERNEL"
cd "$WORK"
cat > t.cu <<'EOF'
#include <cstdio>
__global__ void k(float*a,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)a[i]=a[i]*2.f+1.f;}
int main(){
  cudaDeviceProp p; cudaGetDeviceProperties(&p,0);
  int clk=0, mclk=0;
  cudaDeviceGetAttribute(&clk,  cudaDevAttrClockRate, 0);
  cudaDeviceGetAttribute(&mclk, cudaDevAttrMemoryClockRate, 0);
  printf("name=%s cc=%d.%d SMs=%d L2=%d B smem/block=%zu smem/SM=%zu regs/SM=%d maxThr/SM=%d clk=%d kHz memclk=%d kHz busw=%d\n",
         p.name,p.major,p.minor,p.multiProcessorCount,p.l2CacheSize,p.sharedMemPerBlock,
         p.sharedMemPerMultiprocessor,p.regsPerMultiprocessor,p.maxThreadsPerMultiProcessor,
         clk,mclk,p.memoryBusWidth);
  int n=1<<24; float*a; cudaMalloc(&a,n*4); cudaMemset(a,0,n*4);
  k<<<(n+255)/256,256>>>(a,n);
  cudaError_t e=cudaDeviceSynchronize();
  printf("kernel: %s\n", cudaGetErrorString(e));
  return e!=cudaSuccess;
}
EOF
run 'nvcc -O3 -arch=sm_75 -Xptxas -v t.cu -o t'
run './t'

sec "NCU: basic metrics (go/no-go)"
run 'ncu --metrics gpu__time_duration.sum,dram__bytes.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum ./t'

sec "NCU: full planned metric list, plan settings"
run 'ncu -k regex:"^k$" -c 1 --clock-control base --cache-control all --csv --page raw --metrics gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,dram__bytes_read.sum,dram__bytes_write.sum,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,smsp__sass_thread_inst_executed_op_dadd_pred_on.sum,smsp__sass_thread_inst_executed_op_dmul_pred_on.sum,smsp__sass_thread_inst_executed_op_dfma_pred_on.sum,smsp__sass_thread_inst_executed_op_integer_pred_on.sum,sm__warps_active.avg.pct_of_peak_sustained_active,sm__maximum_warps_per_active_cycle_pct,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,launch__registers_per_thread,launch__block_size,launch__grid_size,launch__occupancy_limit_registers ./t'

sec "ENV / DISK"
run 'python3 --version; which python3 conda'
run 'quota -s 2>/dev/null'
run 'df -h "$HOME" /tmp'
run 'nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv'

cd - >/dev/null; rm -rf "$WORK"
echo; echo "Done. Log written to $(pwd)/$LOG"
