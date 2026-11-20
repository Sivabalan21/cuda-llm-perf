// out = transpose(in) for an N x N row-major float matrix: out[j][i] = in[i][j].
// One thread per element, 2D block. Reads walk along a row of `in` (coalesced);
// writes walk down a column of `out` (stride N floats between neighbouring
// threads) -> uncoalesced stores.
// Origin: new kernel written for this project.
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/novel/transpose_naive/k.cu -o build/novel/transpose_naive
// Run:   build/novel/transpose_naive --n N --block B   (N = matrix side; B threads -> 2D block, see meta.yaml)
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"

__global__ void transpose_naive(const float* __restrict__ in, float* __restrict__ out, int n)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;   // column of `in`
    const int row = blockIdx.y * blockDim.y + threadIdx.y;   // row of `in`
    if (row < n && col < n)
        out[(size_t)col * n + row] = in[(size_t)row * n + col];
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
      fprintf(stderr, "transpose_naive: --block must be one of 64, 128, 256, 512, 1024\n");
      std::exit(2);
  }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "transpose_naive", "matrix side (N x N floats)");
  if (a.n > 16384) { fprintf(stderr, "transpose_naive: N must be <= 16384\n"); return 2; }
  int bx, by;
  block_shape(a.block, &bx, &by);
  const int n = (int)a.n;
  const size_t nn = (size_t)n * n;
  const size_t bytes = nn * sizeof(float);

  std::vector<float> h_in(nn), h_out(nn);
  unsigned int seed = 12345u;  // fixed LCG seed: same inputs every run
  for (size_t i = 0; i < nn; i++) {
    seed = seed * 1664525u + 1013904223u;
    h_in[i] = (float)(seed >> 8) * (1.0f / 16777216.0f);  // [0, 1), 24 random bits
  }

  float *d_in, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_out, 0xff, bytes));  // NaN: unwritten elements fail the check

  const dim3 block(bx, by);
  const dim3 grid((n + bx - 1) / bx, (n + by - 1) / by);
  const long total_blocks = (long)grid.x * grid.y;
  auto launch = [&](cudaStream_t s) { transpose_naive<<<grid, block, 0, s>>>(d_in, d_out, n); };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++)
        if (!(h_out[(size_t)j * n + i] == h_in[(size_t)i * n + j])) return false;
    return true;
  };
  char extra[64];
  snprintf(extra, sizeof extra, "\"block_x\": %d, \"block_y\": %d", bx, by);
  int rc = bench::run("transpose_naive", a, total_blocks, launch, verify, extra);
  cudaFree(d_in); cudaFree(d_out);
  return rc;
}
