// C = A * B for N x N row-major float matrices with TILE x TILE shared-memory
// tiles: each block stages a TILE-wide strip of A and of B into shared memory,
// one element per thread, then every thread does TILE FMAs from shared memory.
// TILE = sqrt(threads per block): --block 64 -> 8, 256 -> 16, 1024 -> 32
// (compile-time template parameter, static shared memory).
// Origin: new kernel written for this project.
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/novel/sgemm_tiled/k.cu -o build/novel/sgemm_tiled
// Run:   build/novel/sgemm_tiled --n N --block B   (N = matrix side; B in {64, 256, 1024})
// Check: elements are compared with a double-accumulated CPU product, tolerance
// 1e-4 * sum_k |a_ik b_kj|. For N <= 512 every element is checked; for larger N
// a fixed pseudo-random sample of 4096 elements (plus two corners).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"

template <int TILE>
__global__ void sgemm_tiled(const float* __restrict__ A, const float* __restrict__ B,
                            float* __restrict__ C, int n)
{
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;

    float acc = 0.0f;
    for (int k0 = 0; k0 < n; k0 += TILE) {
        // out-of-range elements are stored as 0 so they add nothing
        As[ty][tx] = (row < n && k0 + tx < n) ? A[(size_t)row * n + (k0 + tx)] : 0.0f;
        Bs[ty][tx] = (k0 + ty < n && col < n) ? B[(size_t)(k0 + ty) * n + col] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < TILE; k++)
            acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < n && col < n) C[(size_t)row * n + col] = acc;
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "sgemm_tiled", "matrix side (A, B, C are N x N floats)");
  if (a.n > 8192) { fprintf(stderr, "sgemm_tiled: N must be <= 8192\n"); return 2; }
  int tile;
  switch (a.block) {
    case 64:   tile = 8;  break;
    case 256:  tile = 16; break;
    case 1024: tile = 32; break;
    default:
      fprintf(stderr, "sgemm_tiled: --block must be one of 64, 256, 1024 (TILE x TILE threads)\n");
      return 2;
  }
  const int n = (int)a.n;
  const size_t nn = (size_t)n * n;
  const size_t bytes = nn * sizeof(float);

  std::vector<float> hA(nn), hB(nn), hC(nn);
  unsigned int seed = 12345u;  // fixed LCG seed: same inputs every run
  auto urand = [&]() {         // uniform in [-1, 1)
    seed = seed * 1664525u + 1013904223u;
    return (float)(seed >> 8) * (2.0f / 16777216.0f) - 1.0f;
  };
  for (size_t i = 0; i < nn; i++) hA[i] = urand();
  for (size_t i = 0; i < nn; i++) hB[i] = urand();

  float *dA, *dB, *dC;
  CUDA_CHECK(cudaMalloc(&dA, bytes));
  CUDA_CHECK(cudaMalloc(&dB, bytes));
  CUDA_CHECK(cudaMalloc(&dC, bytes));
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(dC, 0xff, bytes));  // NaN: unwritten elements fail the check

  const dim3 block(tile, tile);
  const dim3 grid((n + tile - 1) / tile, (n + tile - 1) / tile);
  const long total_blocks = (long)grid.x * grid.y;
  auto launch = [&](cudaStream_t s) {
    if (tile == 8)       sgemm_tiled<8><<<grid, block, 0, s>>>(dA, dB, dC, n);
    else if (tile == 16) sgemm_tiled<16><<<grid, block, 0, s>>>(dA, dB, dC, n);
    else                 sgemm_tiled<32><<<grid, block, 0, s>>>(dA, dB, dC, n);
  };

  auto check_elem = [&](int r, int c) {
    double sum = 0.0, sabs = 0.0;
    for (int k = 0; k < n; k++) {
      double t = (double)hA[(size_t)r * n + k] * (double)hB[(size_t)k * n + c];
      sum += t;
      sabs += fabs(t);
    }
    double d = fabs((double)hC[(size_t)r * n + c] - sum);
    return d <= 1e-4 * sabs + 1e-6;  // false for NaN
  };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));
    if (n <= 512) {
      for (int r = 0; r < n; r++)
        for (int c = 0; c < n; c++)
          if (!check_elem(r, c)) return false;
      return true;
    }
    if (!check_elem(0, 0) || !check_elem(n - 1, n - 1)) return false;
    unsigned int vs = 987654321u;  // fixed sample
    for (int t = 0; t < 4096; t++) {
      vs = vs * 1664525u + 1013904223u;
      int r = (int)((vs >> 8) % (unsigned)n);
      vs = vs * 1664525u + 1013904223u;
      int c = (int)((vs >> 8) % (unsigned)n);
      if (!check_elem(r, c)) return false;
    }
    return true;
  };
  char extra[32];
  snprintf(extra, sizeof extra, "\"tile\": %d", tile);
  int rc = bench::run("sgemm_tiled", a, total_blocks, launch, verify, extra);
  cudaFree(dA); cudaFree(dB); cudaFree(dC);
  return rc;
}
