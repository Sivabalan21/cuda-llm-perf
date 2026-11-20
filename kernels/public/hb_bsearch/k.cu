// Binary search: for each of 2n float keys, find its position in a sorted
// array of n floats (classic low/high loop, ~log2(n) dependent loads at
// random positions). Latency-bound gather with a data-dependent loop.
// Origin: HeCBench bsearch-cuda/main.cu @ 4426c9fbdbb5e54b3776bf04a72774f8da4973b3,
// kernel kernel_BS<float> (BSD-3-Clause; Copyright (c) 2020 Argonne National
// Laboratory, 2020- Oak Ridge National Laboratory (Zheming Jin)).
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/public/hb_bsearch/k.cu -o build/public/hb_bsearch
// Run:   build/public/hb_bsearch --n N --block B   (N = sorted array length; 2N keys are searched)
#include <vector>

#include "bench_util.cuh"
#include "../common/hecbench_util.h"

#ifndef Real_t
#define Real_t float
#endif

template <typename T>
__global__ void kernel_BS(const T* __restrict__ acc_a,
           const T* __restrict__ acc_z,
            size_t* __restrict__ acc_r,
           const size_t zSize,
           const size_t n)
{
  size_t i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= zSize) return;
  T z = acc_z[i];
  size_t low = 0;
  size_t high = n;
  while (high - low > 1) {
    size_t mid = low + (high - low)/2;
    if (z < acc_a[mid])
      high = mid;
    else
      low = mid;
  }
  acc_r[i] = low;
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hb_bsearch", "sorted array length (2n keys are searched)");
  hb::require_block_std("hb_bsearch", a.block);
  hb::require(a.n >= 2 && a.n <= (1L << 24), "hb_bsearch", "n must be in [2, 2^24] (array values i are exact floats)");
  const size_t aSize = (size_t)a.n;
  const size_t zSize = 2 * aSize;
  const size_t N = aSize - 1;  // as upstream: the search range is [0, aSize-1)

  std::vector<Real_t> h_a(aSize), h_z(zSize);
  std::vector<size_t> h_r(zSize);
  for (size_t i = 0; i < aSize; i++) h_a[i] = (Real_t)i;  // strictly ascending
  hb::Rng rng(2);
  for (size_t i = 0; i < zSize; i++) h_z[i] = (Real_t)rng.below(N);  // as upstream: rand() % N

  Real_t *d_a, *d_z;
  size_t* d_r;
  CUDA_CHECK(cudaMalloc(&d_a, sizeof(Real_t) * aSize));
  CUDA_CHECK(cudaMalloc(&d_z, sizeof(Real_t) * zSize));
  CUDA_CHECK(cudaMalloc(&d_r, sizeof(size_t) * zSize));
  CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), sizeof(Real_t) * aSize, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), sizeof(Real_t) * zSize, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_r, 0xff, sizeof(size_t) * zSize));

  const long grid = ((long)zSize + a.block - 1) / a.block;  // as upstream
  auto launch = [&](cudaStream_t s) {
    kernel_BS<Real_t><<<grid, a.block, 0, s>>>(d_a, d_z, d_r, zSize, N);
  };
  // exact reference: the same search on the CPU
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(h_r.data(), d_r, sizeof(size_t) * zSize, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < zSize; i++) {
      size_t low = 0, high = N;
      while (high - low > 1) {
        size_t mid = low + (high - low) / 2;
        if (h_z[i] < h_a[mid]) high = mid; else low = mid;
      }
      if (h_r[i] != low) return false;
    }
    return true;
  };
  int rc = bench::run("hb_bsearch", a, grid, launch, verify);
  cudaFree(d_a); cudaFree(d_z); cudaFree(d_r);
  return rc;
}
