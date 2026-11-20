// Row-wise softmax, naive version: ONE THREAD PER ROW (slice). Each thread walks
// its 784-float row three times (max, sum of exp, normalise), so a warp's loads
// hit 32 different rows (stride 784*4 B, uncoalesced).
// Origin: HeCBench softmax-cuda/main.cu @ 4426c9fbdbb5e54b3776bf04a72774f8da4973b3,
// kernel softMax (BSD-3-Clause; Copyright (c) 2020 Argonne National Laboratory,
// 2020- Oak Ridge National Laboratory (Zheming Jin)).
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/public/hb_softmax/k.cu -o build/public/hb_softmax
// Run:   build/public/hb_softmax --n N --block B   (N = number of rows; each row has 784 floats)
#include <algorithm>
#include <cmath>
#include <vector>

#include "bench_util.cuh"
#include "../common/hecbench_util.h"

#define SLICE_SIZE 784  // upstream default run: ./main 100000 784 0 100

__global__ void softMax(const int numSlice, const int sliceSize,
              const float* src, float* dest)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= numSlice) return;
  float max_ = src[i * sliceSize];
  for (int j = 0; j < sliceSize; j++) {
    max_ = max(max_, src[i * sliceSize + j]);
  }
  float sum = 0;
  for (int j = 0; j < sliceSize; j++) {
    sum += expf(src[i * sliceSize + j] - max_);
  }
  for (int j = 0; j < sliceSize; j++) {
    dest[i * sliceSize + j] = expf(src[i * sliceSize + j] - max_) / sum;
  }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hb_softmax", "number of rows (each row = 784 floats)");
  hb::require_block_std("hb_softmax", a.block);
  hb::require(a.n * (long)SLICE_SIZE < (1L << 31), "hb_softmax", "n * 784 must fit in int");
  const int numSlice = (int)a.n;
  const int sliceSize = SLICE_SIZE;
  const size_t numElem = (size_t)numSlice * sliceSize;

  std::vector<float> in(numElem), out(numElem);
  hb::Rng rng(2);
  for (size_t i = 0; i < numElem; i++) in[i] = (float)(rng.u32() % 13);  // as upstream: rand() % 13

  float *d_in, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in, numElem * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, numElem * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_in, in.data(), numElem * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_out, 0xff, numElem * sizeof(float)));  // NaN: kernel must overwrite

  const long grid = ((long)numSlice + a.block - 1) / a.block;
  auto launch = [&](cudaStream_t s) {
    softMax<<<grid, a.block, 0, s>>>(numSlice, sliceSize, d_in, d_out);
  };
  // Reference in double. The GPU sums 784 terms in fp32 with expf (<= 2 ulp),
  // so outputs (all in (0,1]) agree to ~1e-5 relative; tolerance 1e-4 rel + 1e-6 abs.
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(out.data(), d_out, numElem * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < numSlice; i++) {
      const float* x = &in[(size_t)i * sliceSize];
      double m = x[0];
      for (int j = 0; j < sliceSize; j++) m = std::max(m, (double)x[j]);
      double sum = 0;
      for (int j = 0; j < sliceSize; j++) sum += std::exp((double)x[j] - m);
      for (int j = 0; j < sliceSize; j++) {
        double want = std::exp((double)x[j] - m) / sum;
        if (!bench::close_rel(out[(size_t)i * sliceSize + j], want, 1e-4, 1e-6)) return false;
      }
    }
    return true;
  };
  char extra[64];
  snprintf(extra, sizeof extra, "\"slice_size\": %d", sliceSize);
  int rc = bench::run("hb_softmax", a, grid, launch, verify, extra);
  cudaFree(d_in); cudaFree(d_out);
  return rc;
}
