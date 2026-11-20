// SiLU activation forward, vectorised: out = x / (1 + exp(-x)), each thread
// handles one float4 (16 B load + 16 B store, 4 expf + 4 IEEE divisions);
// a scalar tail loop covers n % 4 leftovers.
// Origin: HeCBench silu-cuda/main.cu @ 4426c9fbdbb5e54b3776bf04a72774f8da4973b3,
// kernel silu_forward_kernel2 (BSD-3-Clause; Copyright (c) 2020 Argonne National
// Laboratory, 2020- Oak Ridge National Laboratory (Zheming Jin)).
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/public/hb_silu/k.cu -o build/public/hb_silu
// Run:   build/public/hb_silu --n N --block B   (N = number of floats)
#include <cmath>
#include <vector>

#include "bench_util.cuh"
#include "../common/hecbench_util.h"

__global__ void silu_forward_kernel2(const float* x, float* out, uint64_t N)
{
  uint64_t i = (uint64_t)blockDim.x * blockIdx.x + threadIdx.x;
  uint64_t vec_count = N / 4;
  if (i < vec_count) {
    float4 x4  = reinterpret_cast<const float4*>(x)[i];
    float4 t4;
    t4.x = x4.x / (1.0f + expf(-x4.x));
    t4.y = x4.y / (1.0f + expf(-x4.y));
    t4.z = x4.z / (1.0f + expf(-x4.z));
    t4.w = x4.w / (1.0f + expf(-x4.w));
    reinterpret_cast<float4*>(out)[i] = t4;
  }
  for (uint64_t j = 4 * vec_count + i; j < N; j += blockDim.x) {
    float x_val = x[j];
    out[j] = x_val / (1.0f + expf(-x_val));
  }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hb_silu", "number of floats");
  hb::require_block_std("hb_silu", a.block);
  const uint64_t N = (uint64_t)a.n;

  // inputs in [-1, 1) as upstream make_random_float
  std::vector<float> h_x(N), h_out(N);
  hb::Rng rng(0);
  for (uint64_t i = 0; i < N; i++) h_x[i] = rng.uniform(-1.f, 1.f);

  float *d_x, *d_out;
  CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_out, 0xff, N * sizeof(float)));

  // as upstream: ceil_div(N/4, block_size) blocks (at least 1 so that n < 4 still launches)
  long grid = (long)((N / 4 + a.block - 1) / a.block);
  if (grid < 1) grid = 1;
  auto launch = [&](cudaStream_t s) { silu_forward_kernel2<<<grid, a.block, 0, s>>>(d_x, d_out, N); };
  // double reference; expf (<= 2 ulp) + IEEE division: tolerance 1e-5 rel + 1e-7 abs
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    uint64_t bad = 0;
    for (uint64_t i = 0; i < N; i++) {
      double xv = h_x[i];
      double want = xv / (1.0 + std::exp(-xv));
      if (!bench::close_rel(h_out[i], want, 1e-5, 1e-7)) {
        if (bad < 5)  // diagnostics for the step-8 probe failure
          fprintf(stderr, "hb_silu mismatch i=%llu x=%.9g got=%.9g want=%.9g\n",
                  (unsigned long long)i, h_x[i], h_out[i], want);
        ++bad;
      }
    }
    if (bad) fprintf(stderr, "hb_silu: %llu of %llu elements wrong\n", (unsigned long long)bad, (unsigned long long)N);
    return bad == 0;
  };
  int rc = bench::run("hb_silu", a, grid, launch, verify);
  cudaFree(d_x); cudaFree(d_out);
  return rc;
}
