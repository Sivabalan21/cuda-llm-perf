//==============================================================
// Copyright © 2019 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================
//
// Mandelbrot set: escape-time iteration count (max 100) for every point of an
// N x N image over [-1.5,0.5] x [-1,1]. Data-dependent loop length -> divergence.
// threadIdx.x indexes ROWS (i) and the output is row-major b[i*cols+j], so the
// stores of a warp are strided by cols*4 bytes.
// Origin: HeCBench mandelbrot-cuda/mandel.hpp @ 4426c9fbdbb5e54b3776bf04a72774f8da4973b3,
// kernel mandel (MIT licence, Intel header above; the kernel is copied verbatim).
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/public/hb_mandelbrot/k.cu -o build/public/hb_mandelbrot
// Run:   build/public/hb_mandelbrot --n N --block B   (N = image side; B -> 2D block 8x8,16x8,16x16,32x16,32x32)
#include <vector>

#include "bench_util.cuh"
#include "../common/hecbench_util.h"

constexpr int max_iterations = 100;  // as upstream

// define a type of floating-point complex number
typedef struct {
	float real;
	float imag;
} ComplexF;

struct MandelParameters {
  int row_count_;
  int col_count_;
  int max_iterations_;

  MandelParameters(int row_count, int col_count, int max_iterations)
      : row_count_(row_count),
        col_count_(col_count),
        max_iterations_(max_iterations) { }

  __host__
  int row_count() const { return row_count_; }
  __host__
  int col_count() const { return col_count_; }
  __host__
  int max_iterations() const { return max_iterations_; }

  // scale from 0..row_count to -1.5..0.5
  __host__ __device__
  float ScaleRow(int i) const { return -1.5f + (i * (2.0f / row_count_)); }

  // scale from 0..col_count to -1..1
  __host__ __device__
  float ScaleCol(int i) const { return -1.0f + (i * (2.0f / col_count_)); }

  // mandelbrot set are points that do not diverge within max_iterations
  __host__ __device__
  int Point(const ComplexF& c) const {
    int count = 0;
    ComplexF z = {0, 0};
    for (int i = 0; i < max_iterations_; ++i) {
      auto r = z.real;
      auto im = z.imag;
      // leave loop if diverging
      if (((r * r) + (im * im)) >= 4.0f) {
        break;
      }
      //z = z * z + c;
      z.real = r*r-im*im + c.real;
      z.imag = 2*r*im + c.imag;

      count++;
    }
    return count;
  }
};

__global__ void mandel(int* b, const MandelParameters* p, const int rows, const int cols) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  int j = blockDim.y * blockIdx.y + threadIdx.y;
  if (i < rows && j < cols)
    b[i * cols + j] = p->Point({p->ScaleRow(i), p->ScaleCol(j)});
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hb_mandelbrot", "image side N (N x N points, int32 output)");
  hb::require_block_std("hb_mandelbrot", a.block);
  hb::require(a.n <= 46340, "hb_mandelbrot", "n must be <= 46340 (n*n fits in int)");
  const int rows = (int)a.n, cols = (int)a.n;
  const size_t pts = (size_t)rows * cols;
  MandelParameters par(rows, cols, max_iterations);

  int* d_b;
  MandelParameters* d_p;
  CUDA_CHECK(cudaMalloc(&d_b, pts * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_p, sizeof(MandelParameters)));
  CUDA_CHECK(cudaMemcpy(d_p, &par, sizeof(MandelParameters), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_b, 0xff, pts * sizeof(int)));  // -1: kernel must overwrite

  const dim3 blk = hb::block2d(a.block);
  const dim3 grid2((rows + blk.x - 1) / blk.x, (cols + blk.y - 1) / blk.y);  // as upstream
  const long grid = (long)grid2.x * grid2.y;
  auto launch = [&](cudaStream_t s) { mandel<<<grid2, blk, 0, s>>>(d_b, d_p, rows, cols); };

  // CPU reference = the same MandelParameters::Point (it is __host__ __device__).
  // FMA contraction on the GPU changes the orbit of points near the set boundary,
  // so a small fraction of counts may differ; as upstream (Mandel::Verify) we
  // allow <= 5% differing points, and require every count within [0, max_iterations].
  // For n > 2048 a fixed sample of every k-th row is checked (CPU time).
  auto verify = [&]() {
    std::vector<int> got(pts);
    CUDA_CHECK(cudaMemcpy(got.data(), d_b, pts * sizeof(int), cudaMemcpyDeviceToHost));
    for (size_t k = 0; k < pts; k++)
      if (got[k] < 0 || got[k] > max_iterations) return false;
    const int row_step = rows > 2048 ? (rows + 2047) / 2048 : 1;
    size_t checked = 0, diff = 0;
    for (int i = 0; i < rows; i += row_step)
      for (int j = 0; j < cols; j++) {
        ComplexF c = {par.ScaleRow(i), par.ScaleCol(j)};
        if (got[(size_t)i * cols + j] != par.Point(c)) diff++;
        checked++;
      }
    return diff * 20 <= checked;
  };
  int rc = bench::run("hb_mandelbrot", a, grid, launch, verify);
  cudaFree(d_b); cudaFree(d_p);
  return rc;
}
