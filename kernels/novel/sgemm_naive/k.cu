// C = A * B for N x N row-major float matrices, one thread per element of C.
// Each thread walks a row of A (same address across threads of a block row ->
// broadcast) and a column of B (coalesced across threadIdx.x); all reuse goes
// through L1/L2, no shared memory.
// Origin: new kernel written for this project.
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/novel/sgemm_naive/k.cu -o build/novel/sgemm_naive
// Run:   build/novel/sgemm_naive --n N --block B   (N = matrix side; B threads -> 2D block, see meta.yaml)
// Check: elements are compared with a double-accumulated CPU product, tolerance
// 1e-4 * sum_k |a_ik b_kj|. For N <= 512 every element is checked; for larger N
// a fixed pseudo-random sample of 4096 elements (plus two corners), to keep the
// CPU reference under a few seconds.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"

__global__ void sgemm_naive(const float* __restrict__ A, const float* __restrict__ B,
                            float* __restrict__ C, int n)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n) return;

    const float* a = A + (size_t)row * n;
    float acc = 0.0f;
    for (int k = 0; k < n; k++)
        acc += a[k] * B[(size_t)k * n + col];
    C[(size_t)row * n + col] = acc;
}

// threads per block -> (x, y) block shape, x first
static void block_shape(int b, int* bx, int* by) {
  switch (b) {
    case 64:   *bx = 8;  *by = 8;  return;
    case 128:  *bx = 16; *by = 8;  return;
    case 256:  *bx = 16; *by = 16; return;
    case 512:  *bx = 32; *by = 16; return;
    case 1024: *bx = 32; *by = 32; return;
    default:
      fprintf(stderr, "sgemm_naive: --block must be one of 64, 128, 256, 512, 1024\n");
      std::exit(2);
  }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "sgemm_naive", "matrix side (A, B, C are N x N floats)");
  if (a.n > 8192) { fprintf(stderr, "sgemm_naive: N must be <= 8192\n"); return 2; }
  int bx, by;
  block_shape(a.block, &bx, &by);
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

  const dim3 block(bx, by);
  const dim3 grid((n + bx - 1) / bx, (n + by - 1) / by);
  const long total_blocks = (long)grid.x * grid.y;
  auto launch = [&](cudaStream_t s) { sgemm_naive<<<grid, block, 0, s>>>(dA, dB, dC, n); };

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
  char extra[64];
  snprintf(extra, sizeof extra, "\"block_x\": %d, \"block_y\": %d", bx, by);
  int rc = bench::run("sgemm_naive", a, total_blocks, launch, verify, extra);
  cudaFree(dA); cudaFree(dB); cudaFree(dC);
  return rc;
}
