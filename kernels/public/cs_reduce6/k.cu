// First-level block sum reduction of n ints, cuda-samples variant 6: each thread first
// accumulates many elements in a grid-stride loop (two per iteration when n is a power
// of two), then a fully unrolled shared-memory tree (blockSize template) + warp shuffle.
// Each block writes ONE partial sum (one launch, no second level); timed alone.
// Origin: NVIDIA/cuda-samples cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu @ 0ec046d5e99d7214cc8e9fbac2cc1e66f3019878, kernel reduce6<int, blockSize, nIsPow2> (BSD-3-Clause)
// Kernel code (and the SharedMemory helper) copied unchanged; the host code is new.
// Grid: upstream caps it at maxBlocks = 64; here the cap is the number of blocks that
// fill the GPU once (SMs * maxThreadsPerSM / B), so every SM gets work.
// Block sizes: 64..512 only. The unrolled tree starts at "blockSize >= 512 && tid < 256",
// so a 1024-thread block would drop half of its values (upstream also stops at 512).
// Build: nvcc -O3 -arch=sm_75 -Xptxas -v -I harness kernels/public/cs_reduce6/k.cu -o build/kernels/cs_reduce6
// Run:   build/kernels/cs_reduce6 --n N --block B   (N = number of int elements to reduce)
#include <cooperative_groups.h>
#include <cstdio>
#include <vector>

#include "bench_util.cuh"
#include "../common/samples_reduction.h"

namespace cg = cooperative_groups;

// ---- begin upstream code (reduction_kernel.cu lines 41-73) ----
// Utility class used to avoid linker errors with extern
// unsized shared memory arrays with templated type
template <class T> struct SharedMemory
{
    __device__ inline operator T *()
    {
        extern __shared__ int __smem[];
        return (T *)__smem;
    }

    __device__ inline operator const T *() const
    {
        extern __shared__ int __smem[];
        return (T *)__smem;
    }
};

// specialize for double to avoid unaligned memory
// access compile errors
template <> struct SharedMemory<double>
{
    __device__ inline operator double *()
    {
        extern __shared__ double __smem_d[];
        return (double *)__smem_d;
    }

    __device__ inline operator const double *() const
    {
        extern __shared__ double __smem_d[];
        return (double *)__smem_d;
    }
};
// ---- end upstream code ----

// ---- begin upstream code (reduction_kernel.cu lines 360-445) ----
/*
    This version adds multiple elements per thread sequentially.  This reduces
   the overall cost of the algorithm while keeping the work complexity O(n) and
   the step complexity O(log n). (Brent's Theorem optimization)

    Note, this kernel needs a minimum of 64*sizeof(T) bytes of shared memory.
    In other words if blockSize <= 32, allocate 64*sizeof(T) bytes.
    If blockSize > 32, allocate blockSize*sizeof(T) bytes.
*/
template <class T, unsigned int blockSize, bool nIsPow2> __global__ void reduce6(T *g_idata, T *g_odata, unsigned int n)
{
    // Handle to thread block group
    cg::thread_block cta   = cg::this_thread_block();
    T               *sdata = SharedMemory<T>();

    // perform first level of reduction,
    // reading from global memory, writing to shared memory
    unsigned int tid      = threadIdx.x;
    unsigned int gridSize = blockSize * gridDim.x;

    T mySum = 0;

    // we reduce multiple elements per thread.  The number is determined by the
    // number of active thread blocks (via gridDim).  More blocks will result
    // in a larger gridSize and therefore fewer elements per thread
    if (nIsPow2) {
        unsigned int i = blockIdx.x * blockSize * 2 + threadIdx.x;
        gridSize       = gridSize << 1;

        while (i < n) {
            mySum += g_idata[i];
            // ensure we don't read out of bounds -- this is optimized away for
            // powerOf2 sized arrays
            if ((i + blockSize) < n) {
                mySum += g_idata[i + blockSize];
            }
            i += gridSize;
        }
    }
    else {
        unsigned int i = blockIdx.x * blockSize + threadIdx.x;
        while (i < n) {
            mySum += g_idata[i];
            i += gridSize;
        }
    }

    // each thread puts its local sum into shared memory
    sdata[tid] = mySum;
    cg::sync(cta);

    // do reduction in shared mem
    if ((blockSize >= 512) && (tid < 256)) {
        sdata[tid] = mySum = mySum + sdata[tid + 256];
    }

    cg::sync(cta);

    if ((blockSize >= 256) && (tid < 128)) {
        sdata[tid] = mySum = mySum + sdata[tid + 128];
    }

    cg::sync(cta);

    if ((blockSize >= 128) && (tid < 64)) {
        sdata[tid] = mySum = mySum + sdata[tid + 64];
    }

    cg::sync(cta);

    cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);

    if (cta.thread_rank() < 32) {
        // Fetch final intermediate sum from 2nd warp
        if (blockSize >= 64)
            mySum += sdata[tid + 32];
        // Reduce final warp using shuffle
        for (int offset = tile32.size() / 2; offset > 0; offset /= 2) {
            mySum += tile32.shfl_down(mySum, offset);
        }
    }

    // write result for this block to global mem
    if (cta.thread_rank() == 0)
        g_odata[blockIdx.x] = mySum;
}
// ---- end upstream code ----

// upstream reduce() wrapper, case 6: isPow2(size) selects the nIsPow2 instantiation
template <unsigned int blockSize>
static void launch_reduce6(bool pow2, long blocks, size_t smem, cudaStream_t s, int* d_idata, int* d_odata,
                           unsigned int n) {
  if (pow2)
    reduce6<int, blockSize, true><<<blocks, blockSize, smem, s>>>(d_idata, d_odata, n);
  else
    reduce6<int, blockSize, false><<<blocks, blockSize, smem, s>>>(d_idata, d_odata, n);
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "cs_reduce6", "number of int elements to reduce");
  samples_reduction::require_block(a.block, {64, 128, 256, 512}, "cs_reduce6");
  if (a.n > (1L << 30)) { fprintf(stderr, "cs_reduce6: n must be <= 2^30\n"); return 2; }
  const unsigned int n = (unsigned int)a.n;
  const std::vector<int> h = samples_reduction::make_input(n);

  const int threads = a.block;
  const bool pow2 = samples_reduction::is_pow2(n);
  int dev = 0, sms = 0, max_thr_sm = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&max_thr_sm, cudaDevAttrMaxThreadsPerMultiProcessor, dev));
  const long max_blocks = (long)sms * (max_thr_sm / threads);
  // upstream getNumBlocksAndThreads (kernel >= 3): blocks = ceil(n / (2*threads)), then min(maxBlocks, blocks)
  long blocks = ((long)n + 2L * threads - 1) / (2L * threads);
  if (blocks > max_blocks) blocks = max_blocks;
  // every per-block partial must fit in an int: <= (elements per block) * 255
  const size_t chunk = pow2 ? 2 * (size_t)threads : (size_t)threads;  // elements a block takes per loop trip
  const size_t step = chunk * (size_t)blocks;
  if ((double)((n + step - 1) / step) * chunk * 255.0 > 2.0e9) {
    fprintf(stderr, "cs_reduce6: n too large for int partial sums at this grid\n");
    return 2;
  }
  const size_t smem = threads * sizeof(int);  // upstream: threads * sizeof(T) for threads > 32

  int *d_idata, *d_odata;
  CUDA_CHECK(cudaMalloc(&d_idata, sizeof(int) * (size_t)n));
  CUDA_CHECK(cudaMalloc(&d_odata, sizeof(int) * (size_t)blocks));
  CUDA_CHECK(cudaMemcpy(d_idata, h.data(), sizeof(int) * (size_t)n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_odata, 0xff, sizeof(int) * (size_t)blocks));  // kernel must overwrite every partial

  auto launch = [&](cudaStream_t s) {
    switch (threads) {  // blockSize is a template parameter, as in the upstream switch
      case 512: launch_reduce6<512>(pow2, blocks, smem, s, d_idata, d_odata, n); break;
      case 256: launch_reduce6<256>(pow2, blocks, smem, s, d_idata, d_odata, n); break;
      case 128: launch_reduce6<128>(pow2, blocks, smem, s, d_idata, d_odata, n); break;
      case 64:  launch_reduce6<64>(pow2, blocks, smem, s, d_idata, d_odata, n); break;
    }
  };
  auto verify = [&]() {
    std::vector<int> got(blocks);
    CUDA_CHECK(cudaMemcpy(got.data(), d_odata, sizeof(int) * (size_t)blocks, cudaMemcpyDeviceToHost));
    // pow2: block b sums chunks of 2B starting at b*2B, stride 2B*grid; else chunks of B, stride B*grid
    return samples_reduction::equal_partials(got, samples_reduction::cpu_partials(h, n, chunk, step, blocks));
  };
  char extra[96];
  snprintf(extra, sizeof extra, "\"n_is_pow2\": %s, \"max_blocks\": %ld", pow2 ? "true" : "false", max_blocks);
  int rc = bench::run("cs_reduce6", a, blocks, launch, verify, extra);
  cudaFree(d_idata); cudaFree(d_odata);
  return rc;
}
