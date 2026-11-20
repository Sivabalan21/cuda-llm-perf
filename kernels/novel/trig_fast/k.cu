// One thread per element, fast SFU intrinsics __expf / __sinf:
//   y[i] = sum_{k=1..8} expf(-0.1 k x[i]) * sinf(k x[i]),   x in [0, 4)
// __expf = FMUL by log2(e) + MUFU.EX2, __sinf = FMUL by 1/(2 pi) + MUFU.SIN:
// 16 SFU (MUFU) ops per element, no range-reduction code, no branches.
// Same math as kernels/novel/trig_accurate (which uses accurate expf / sinf).
// Origin: new kernel written for this project.
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/novel/trig_fast/k.cu -o build/novel/trig_fast
// Run:   build/novel/trig_fast --n N --block B   (N = number of elements; x, y are N floats)
// Check: CPU reference in double from the same float-rounded arguments,
// tolerance 1e-3 absolute + 1e-4 relative (|y| <= 8; __sinf absolute error is
// ~2^-21.4 plus ~|arg| * 2^-24 from the argument scaling, args < 32; __expf
// error is a few ulp for args in (-3.2, 0]).
// For N > 2^23 a fixed evenly strided sample of 2^20 elements (plus the last)
// is checked to keep the CPU time small.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"

__global__ void trig_fast(const float* __restrict__ x, float* __restrict__ y, size_t n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    float acc = 0.0f;
#pragma unroll
    for (int k = 1; k <= 8; k++) {
        const float kf = (float)k;
        acc += __expf(-0.1f * kf * v) * __sinf(kf * v);
    }
    y[i] = acc;
}

static double reference(float v) {
  double acc = 0.0;
  for (int k = 1; k <= 8; k++) {
    const float kf = (float)k;
    const float e_arg = -0.1f * kf * v;  // same float roundings as the device
    const float s_arg = kf * v;
    acc += exp((double)e_arg) * sin((double)s_arg);
  }
  return acc;
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "trig_fast", "number of elements (x and y are N floats)");
  if (a.n > (1L << 29)) { fprintf(stderr, "trig_fast: N must be <= 2^29\n"); return 2; }
  const size_t n = (size_t)a.n;
  const size_t bytes = n * sizeof(float);

  std::vector<float> hx(n), hy(n);
  unsigned int seed = 12345u;  // fixed LCG seed: same inputs every run
  for (size_t i = 0; i < n; i++) {
    seed = seed * 1664525u + 1013904223u;
    hx[i] = (float)(seed >> 8) * (4.0f / 16777216.0f);  // [0, 4)
  }

  float *dx, *dy;
  CUDA_CHECK(cudaMalloc(&dx, bytes));
  CUDA_CHECK(cudaMalloc(&dy, bytes));
  CUDA_CHECK(cudaMemcpy(dx, hx.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(dy, 0xff, bytes));  // NaN: unwritten elements fail the check

  const int threads = a.block;
  const long blocks = (long)((n + threads - 1) / threads);
  auto launch = [&](cudaStream_t s) { trig_fast<<<blocks, threads, 0, s>>>(dx, dy, n); };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(hy.data(), dy, bytes, cudaMemcpyDeviceToHost));
    const size_t step = n > ((size_t)1 << 23) ? n / ((size_t)1 << 20) : 1;
    for (size_t i = 0; i < n; i += step)
      if (!bench::close_rel(hy[i], reference(hx[i]), 1e-4, 1e-3)) return false;
    return bench::close_rel(hy[n - 1], reference(hx[n - 1]), 1e-4, 1e-3);
  };
  int rc = bench::run("trig_fast", a, blocks, launch, verify);
  cudaFree(dx); cudaFree(dy);
  return rc;
}
