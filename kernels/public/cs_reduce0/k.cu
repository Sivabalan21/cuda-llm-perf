// First-level block sum reduction of n ints, cuda-samples variant 0: interleaved addressing with a modulo test (divergent warps, slow %).
// Each block writes ONE partial sum (one launch, no second level); timed alone.
// Origin: NVIDIA/cuda-samples cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu @ 0ec046d5e99d7214cc8e9fbac2cc1e66f3019878, kernel reduce0<int> (BSD-3-Clause)
// Kernel code (and the SharedMemory helper) copied unchanged; the host code is new.
// Build: nvcc -O3 -arch=sm_75 -Xptxas -v -I harness kernels/public/cs_reduce0/k.cu -o build/kernels/cs_reduce0
// Run:   build/kernels/cs_reduce0 --n N --block B   (N = number of int elements to reduce)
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

// ---- begin upstream code (reduction_kernel.cu lines 93-131) ----
/*
    Parallel sum reduction using shared memory
    - takes log(n) steps for n input elements
    - uses n threads
    - only works for power-of-2 arrays
*/

/* This reduction interleaves which threads are active by using the modulo
   operator.  This operator is very expensive on GPUs, and the interleaved
   inactivity means that no whole warps are active, which is also very
   inefficient */
template <class T> __global__ void reduce0(T *g_idata, T *g_odata, unsigned int n)
{
    // Handle to thread block group
    cg::thread_block cta   = cg::this_thread_block();
    T               *sdata = SharedMemory<T>();

    // load shared mem
    unsigned int tid = threadIdx.x;
    unsigned int i   = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = (i < n) ? g_idata[i] : 0;

    cg::sync(cta);

    // do reduction in shared mem
    for (unsigned int s = 1; s < blockDim.x; s *= 2) {
        // modulo arithmetic is slow!
        if ((tid % (2 * s)) == 0) {
            sdata[tid] += sdata[tid + s];
        }

        cg::sync(cta);
    }

    // write result for this block to global mem
    if (tid == 0)
        g_odata[blockIdx.x] = sdata[0];
}
// ---- end upstream code ----

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "cs_reduce0", "number of int elements to reduce");
  samples_reduction::require_block(a.block, {64, 128, 256, 512, 1024}, "cs_reduce0");
  if (a.n > (1L << 30)) { fprintf(stderr, "cs_reduce0: n must be <= 2^30\n"); return 2; }
  const unsigned int n = (unsigned int)a.n;
  const std::vector<int> h = samples_reduction::make_input(n);

  const int threads = a.block;
  // upstream getNumBlocksAndThreads: one element per thread for kernels 0-2, two for kernel 3
  const long per_block = (long)1 * threads;
  const long blocks = ((long)n + per_block - 1) / per_block;
  // upstream: smemSize = (threads <= 32) ? 2 * threads * sizeof(T) : threads * sizeof(T); threads >= 64 here
  const size_t smem = threads * sizeof(int);

  int *d_idata, *d_odata;
  CUDA_CHECK(cudaMalloc(&d_idata, sizeof(int) * (size_t)n));
  CUDA_CHECK(cudaMalloc(&d_odata, sizeof(int) * (size_t)blocks));
  CUDA_CHECK(cudaMemcpy(d_idata, h.data(), sizeof(int) * (size_t)n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_odata, 0xff, sizeof(int) * (size_t)blocks));  // kernel must overwrite every partial

  auto launch = [&](cudaStream_t s) { reduce0<int><<<blocks, threads, smem, s>>>(d_idata, d_odata, n); };
  auto verify = [&]() {
    std::vector<int> got(blocks);
    CUDA_CHECK(cudaMemcpy(got.data(), d_odata, sizeof(int) * (size_t)blocks, cudaMemcpyDeviceToHost));
    // block b reduces elements [b*per_block, (b+1)*per_block) (clipped to n); exact integer check
    return samples_reduction::equal_partials(got, samples_reduction::cpu_partials(h, n, per_block, n, blocks));
  };
  int rc = bench::run("cs_reduce0", a, blocks, launch, verify);
  cudaFree(d_idata); cudaFree(d_odata);
  return rc;
}
