// out = transpose(in) for an N x N row-major float matrix, through a 32x32
// shared-memory tile padded to 32x33 (no bank conflicts on the column read).
// Block = 32 x (B/32) threads; each thread copies 32/(B/32) rows of the tile in
// and out, so both global reads and global writes are coalesced.
// Origin: new kernel written for this project.
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/novel/transpose_tiled/k.cu -o build/novel/transpose_tiled
// Run:   build/novel/transpose_tiled --n N --block B   (N = matrix side; block = 32 x B/32)
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"

#define TILE 32

__global__ void transpose_tiled(const float* __restrict__ in, float* __restrict__ out, int n)
{
    __shared__ float tile[TILE][TILE + 1];   // +1 column: tile[tx][r] hits 32 different banks

    const int tile_col = blockIdx.x * TILE;   // first column of `in` covered by this block
    const int tile_row = blockIdx.y * TILE;   // first row of `in`

    // load: thread (tx, ty) reads rows ty, ty + blockDim.y, ... of the input tile
    int x = tile_col + threadIdx.x;
    for (int r = threadIdx.y; r < TILE; r += blockDim.y) {
        const int y = tile_row + r;
        if (x < n && y < n) tile[r][threadIdx.x] = in[(size_t)y * n + x];
    }
    __syncthreads();

    // store: output row = input column, output column = input row
    x = tile_row + threadIdx.x;
    for (int r = threadIdx.y; r < TILE; r += blockDim.y) {
        const int y = tile_col + r;
        if (x < n && y < n) out[(size_t)y * n + x] = tile[threadIdx.x][r];
    }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "transpose_tiled", "matrix side (N x N floats)");
  if (a.n > 16384) { fprintf(stderr, "transpose_tiled: N must be <= 16384\n"); return 2; }
  if (a.block % TILE != 0 || a.block < 64) {
    fprintf(stderr, "transpose_tiled: --block must be one of 64, 128, 256, 512, 1024\n");
    return 2;
  }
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

  const dim3 block(TILE, a.block / TILE);
  const dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
  const long total_blocks = (long)grid.x * grid.y;
  auto launch = [&](cudaStream_t s) { transpose_tiled<<<grid, block, 0, s>>>(d_in, d_out, n); };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++)
        if (!(h_out[(size_t)j * n + i] == h_in[(size_t)i * n + j])) return false;
    return true;
  };
  char extra[64];
  snprintf(extra, sizeof extra, "\"block_x\": %d, \"block_y\": %d", TILE, a.block / TILE);
  int rc = bench::run("transpose_tiled", a, total_blocks, launch, verify, extra);
  cudaFree(d_in); cudaFree(d_out);
  return rc;
}
