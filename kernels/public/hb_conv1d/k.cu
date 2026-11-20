// 1D convolution (mask width 9, mask in __constant__ memory), tiled version:
// each block stages blockDim.x inputs plus 4 halo cells on each side in dynamic
// shared memory, then each thread does a 9-tap dot product from shared memory.
// Origin: HeCBench convolution1D-cuda/main.cu @ 4426c9fbdbb5e54b3776bf04a72774f8da4973b3,
// kernel conv1d_tiled<float> (BSD-3-Clause; Copyright (c) 2020 Argonne National
// Laboratory, 2020- Oak Ridge National Laboratory (Zheming Jin)). Algorithm from
// Kirk & Hwu, "Programming Massively Parallel Processors", ch. 7.
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/public/hb_conv1d/k.cu -o build/public/hb_conv1d
// Run:   build/public/hb_conv1d --n N --block B   (N = input length, a multiple of 1024)
#include <vector>

#include "bench_util.cuh"
#include "../common/hecbench_util.h"

#define MAX_MASK_WIDTH 10
#define MASK_WIDTH 9  // upstream sweeps 3, 5, 7, 9; the widest is used here

template<typename T>
__constant__ T mask [MAX_MASK_WIDTH];

template<typename T>
__global__ void conv1d_tiled(const T *__restrict__ in,
                        T *__restrict__ out,
                  const int input_width,
                  const int mask_width)
{
  extern __shared__ unsigned char smem[]; // TILE_SIZE + MAX_MASK_WIDTH - 1;
  T *tile = reinterpret_cast<T*>(smem);
  int i = threadIdx.x + blockIdx.x * blockDim.x;

  int n = mask_width / 2;  // last n cells of the previous tile

  // load left cells
  int halo_left = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
  if (threadIdx.x >= blockDim.x - n)
     tile[threadIdx.x - (blockDim.x - n)] = halo_left < 0 ? 0 : in[halo_left];

  // load center cells
  tile[n + threadIdx.x] = in[blockIdx.x * blockDim.x + threadIdx.x];

  // load right cells
  int halo_right = (blockIdx.x + 1) * blockDim.x + threadIdx.x;
  if (threadIdx.x < n)
     tile[threadIdx.x + blockDim.x + n] = halo_right >= input_width ? 0 : in[halo_right];

  __syncthreads();

  T s = 0;
  for (int j = 0; j < mask_width; j++)
    s += tile[threadIdx.x + j] * mask<T>[j];

  out[i] = s;
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hb_conv1d", "input length (multiple of 1024)");
  hb::require_block_std("hb_conv1d", a.block);
  hb::require(a.n % 1024 == 0 && a.n < (1L << 30), "hb_conv1d", "n must be a multiple of 1024 and < 2^30");
  const int input_width = (int)a.n;
  const int mask_width = MASK_WIDTH;
  const size_t bytes = (size_t)input_width * sizeof(float);

  // as upstream: inputs rand() % 256, mask all ones -> every sum is an exact small integer
  std::vector<float> h_in(input_width), h_out(input_width);
  hb::Rng rng(123);
  for (int i = 0; i < input_width; i++) h_in[i] = (float)(rng.u32() % 256);
  float h_mask[MAX_MASK_WIDTH];
  for (int i = 0; i < MAX_MASK_WIDTH; i++) h_mask[i] = 1;

  float *d_in, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_out, 0xff, bytes));
  CUDA_CHECK(cudaMemcpyToSymbol(mask<float>, h_mask, mask_width * sizeof(float)));

  const long grid = input_width / a.block;  // as upstream: input_width / bs
  const size_t sm_bytes = (a.block + MAX_MASK_WIDTH - 1) * sizeof(float);  // as upstream
  auto launch = [&](cudaStream_t s) {
    conv1d_tiled<float><<<grid, a.block, sm_bytes, s>>>(d_in, d_out, input_width, mask_width);
  };
  // exact reference (integer-valued floats, sums <= 9*255)
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < input_width; i++) {
      float s = 0;
      int start = i - mask_width / 2;
      for (int j = 0; j < mask_width; j++)
        if (start + j >= 0 && start + j < input_width) s += h_in[start + j] * h_mask[j];
      if (h_out[i] != s) return false;
    }
    return true;
  };
  char extra[64];
  snprintf(extra, sizeof extra, "\"mask_width\": %d", mask_width);
  int rc = bench::run("hb_conv1d", a, grid, launch, verify, extra);
  cudaFree(d_in); cudaFree(d_out);
  return rc;
}
