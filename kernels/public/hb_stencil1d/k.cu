// 1D stencil (radius 7, integer sum of 15 neighbours) through a shared-memory
// tile of BLOCK_SIZE + 2*RADIUS ints; threads with threadIdx.x < RADIUS also
// load the left/right halo.
// Origin: HeCBench stencil1d-cuda/stencil_1d.cu @ 4426c9fbdbb5e54b3776bf04a72774f8da4973b3,
// kernel stencil_1d (BSD-3-Clause; Copyright (c) 2020 Argonne National Laboratory,
// 2020- Oak Ridge National Laboratory (Zheming Jin)).
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/public/hb_stencil1d/k.cu -o build/public/hb_stencil1d
// Run:   build/public/hb_stencil1d --n N --block B   (N = array length, a multiple of 1024)
#include <vector>

#include "bench_util.cuh"
#include "../common/hecbench_util.h"

#define RADIUS 7

// BLOCK_SIZE was a #define (256) upstream; it is a template parameter here so
// the shared tile can follow --block.
template <int BLOCK_SIZE>
__global__ void stencil_1d(const int *__restrict__ in, int *__restrict__ out)
{
  __shared__ int temp[BLOCK_SIZE + 2 * RADIUS];
  int gindex = threadIdx.x + blockIdx.x * blockDim.x;
  int lindex = threadIdx.x + RADIUS;

  // Read input elements into shared memory
  temp[lindex] = in[gindex];

  // At both end of a block, the sliding window moves beyond the block boundary.
  if (threadIdx.x < RADIUS) {
    temp[lindex - RADIUS] = (gindex < RADIUS) ? 0 : in[gindex - RADIUS];
    temp[lindex + BLOCK_SIZE] = in[gindex + BLOCK_SIZE];
  }

  // Synchronize (ensure all the threads will be completed before continue)
  __syncthreads();

  // Apply the 1D stencil
  int result = 0;
  for (int offset = -RADIUS ; offset <= RADIUS ; offset++)
    result += temp[lindex + offset];

  // Store the result
  out[gindex] = result;
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hb_stencil1d", "array length (multiple of 1024)");
  hb::require_block_std("hb_stencil1d", a.block);
  hb::require(a.n % 1024 == 0 && a.n < (1L << 31) - RADIUS, "hb_stencil1d", "n must be a multiple of 1024 and fit in int");
  const int length = (int)a.n;
  const size_t pad = (size_t)length + RADIUS;  // the last block reads RADIUS elements past the end (as upstream)

  // values in [0, 1000) so the 15-term sums cannot overflow
  std::vector<int> h_in(pad), h_out(length);
  hb::Rng rng(123);
  for (size_t i = 0; i < pad; i++) h_in[i] = (int)(rng.u32() % 1000);

  int *d_in, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in, pad * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_out, (size_t)length * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), pad * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_out, 0xff, (size_t)length * sizeof(int)));

  const long grid = length / a.block;  // as upstream: length / BLOCK_SIZE (no tail)
  auto launch = [&](cudaStream_t s) {
    switch (a.block) {
      case 64: stencil_1d<64><<<grid, 64, 0, s>>>(d_in, d_out); break;
      case 128: stencil_1d<128><<<grid, 128, 0, s>>>(d_in, d_out); break;
      case 256: stencil_1d<256><<<grid, 256, 0, s>>>(d_in, d_out); break;
      case 512: stencil_1d<512><<<grid, 512, 0, s>>>(d_in, d_out); break;
      case 1024: stencil_1d<1024><<<grid, 1024, 0, s>>>(d_in, d_out); break;
    }
  };
  // exact integer reference: out[i] = sum of in[i-7 .. i+7], indices < 0 count as 0
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, (size_t)length * sizeof(int), cudaMemcpyDeviceToHost));
    for (long i = 0; i < length; i++) {
      int s = 0;
      for (long j = i - RADIUS; j <= i + RADIUS; j++) s += j < 0 ? 0 : h_in[j];
      if (h_out[i] != s) return false;
    }
    return true;
  };
  int rc = bench::run("hb_stencil1d", a, grid, launch, verify);
  cudaFree(d_in); cudaFree(d_out);
  return rc;
}
