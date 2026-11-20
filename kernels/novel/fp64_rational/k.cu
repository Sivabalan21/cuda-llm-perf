// Double precision, one thread per element:
//   y[i] = p(x)/q(x) + 1/(1 + x^2) - x/(2 + x^2)
// with degree-4 polynomials p, q evaluated by Horner (8 DFMA) and three IEEE
// double divisions (each a reciprocal + Newton sequence in DFMA).
// x in [0, 2) and q has positive coefficients (q >= 1.5), so no division by ~0.
// Origin: new kernel written for this project.
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/novel/fp64_rational/k.cu -o build/novel/fp64_rational
// Run:   build/novel/fp64_rational --n N --block B   (N = number of elements; x, y are N doubles)
// Check: CPU evaluates the same expression in double; the GPU contracts Horner
// steps into FMAs, so the tolerance is 1e-12 relative + 1e-12 absolute.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"

__host__ __device__ inline double rational_fn(double x)
{
    const double p = (((0.3 * x - 1.2) * x + 0.7) * x + 2.5) * x - 0.4;
    const double q = (((0.25 * x + 0.1) * x + 0.5) * x + 0.2) * x + 1.5;
    const double x2 = x * x;
    return p / q + 1.0 / (1.0 + x2) - x / (2.0 + x2);
}

__global__ void fp64_rational(const double* __restrict__ x, double* __restrict__ y, size_t n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = rational_fn(x[i]);
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "fp64_rational", "number of elements (x and y are N doubles)");
  if (a.n > (1L << 28)) { fprintf(stderr, "fp64_rational: N must be <= 2^28\n"); return 2; }
  const size_t n = (size_t)a.n;
  const size_t bytes = n * sizeof(double);

  std::vector<double> hx(n), hy(n);
  unsigned int seed = 12345u;  // fixed LCG seed: same inputs every run
  for (size_t i = 0; i < n; i++) {
    seed = seed * 1664525u + 1013904223u;
    hx[i] = (double)(seed >> 8) * (2.0 / 16777216.0);  // [0, 2)
  }

  double *dx, *dy;
  CUDA_CHECK(cudaMalloc(&dx, bytes));
  CUDA_CHECK(cudaMalloc(&dy, bytes));
  CUDA_CHECK(cudaMemcpy(dx, hx.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(dy, 0xff, bytes));  // NaN: unwritten elements fail the check

  const int threads = a.block;
  const long blocks = (long)((n + threads - 1) / threads);
  auto launch = [&](cudaStream_t s) { fp64_rational<<<blocks, threads, 0, s>>>(dx, dy, n); };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(hy.data(), dy, bytes, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; i++)
      if (!bench::close_rel(hy[i], rational_fn(hx[i]), 1e-12, 1e-12)) return false;
    return true;
  };
  int rc = bench::run("fp64_rational", a, blocks, launch, verify);
  cudaFree(dx); cudaFree(dy);
  return rc;
}
