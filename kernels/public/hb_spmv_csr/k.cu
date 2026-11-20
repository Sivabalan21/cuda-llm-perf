// Scalar CSR sparse matrix-vector product y = A x: one thread per row walks
// its nonzeros (64-bit row/column indices), gathering x[col] at random columns.
// Uncoalesced per-thread streams through values/col_indices + random gathers;
// load imbalance from varying row lengths.
// Origin: HeCBench simpleSpmv-cuda/kernels.cu (REAL from mv.h)
// @ 4426c9fbdbb5e54b3776bf04a72774f8da4973b3, kernel mv_csr.
// Licence (HeCBench simpleSpmv-cuda/LICENSE): BSD-3-Clause,
//   Copyright (c) 2020 - 2021 HPCAS Lab (https://passlab.github.io) from University
//   of North Carolina at Charlotte. All rights reserved.
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/public/hb_spmv_csr/k.cu -o build/public/hb_spmv_csr
// Run:   build/public/hb_spmv_csr --n N --block B   (N = rows of the square sparse matrix, 16..48 nonzeros/row)
#include <algorithm>
#include <cmath>
#include <vector>

#include "bench_util.cuh"
#include "../common/hecbench_util.h"

#define REAL float

__global__ void mv_csr(const size_t num_rows,
                       const size_t *row_indices,
                       const size_t *col_indices,
                       const REAL *values,
                       const REAL *x,
                             REAL *y)
{
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_rows) {
    size_t row_start = row_indices[i];
    size_t row_end = row_indices[i+1];

    REAL temp = 0;
    for(size_t n = row_start; n < row_end; n++){
      temp += values[n] * x[col_indices[n]];
    }
    y[i] = temp;
  }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hb_spmv_csr", "rows of the square CSR matrix (avg 32 nonzeros per row)");
  hb::require_block_std("hb_spmv_csr", a.block);
  hb::require(a.n < (1L << 31), "hb_spmv_csr", "n must fit in int");
  const size_t num_rows = (size_t)a.n;

  // Random sparse matrix generated directly in CSR: row r has 16 + (rand % 33)
  // nonzeros (mean 32) at uniformly random, sorted columns; values in [1, 2)
  // (as upstream drand48()+1); x in [0, 1).
  hb::Rng rng(4096);
  std::vector<size_t> row_indices(num_rows + 1);
  row_indices[0] = 0;
  for (size_t r = 0; r < num_rows; r++) row_indices[r + 1] = row_indices[r] + 16 + rng.below(33);
  const size_t nnz = row_indices[num_rows];
  std::vector<size_t> col_indices(nnz);
  std::vector<REAL> values(nnz), x(num_rows), y(num_rows);
  for (size_t r = 0; r < num_rows; r++) {
    for (size_t k = row_indices[r]; k < row_indices[r + 1]; k++) col_indices[k] = rng.below(num_rows);
    std::sort(col_indices.begin() + row_indices[r], col_indices.begin() + row_indices[r + 1]);
  }
  for (size_t k = 0; k < nnz; k++) values[k] = rng.uniform(1.f, 2.f);
  for (size_t r = 0; r < num_rows; r++) x[r] = rng.uniform();

  size_t *d_row_indices, *d_col_indices;
  REAL *d_values, *d_x, *d_y;
  CUDA_CHECK(cudaMalloc(&d_row_indices, (num_rows + 1) * sizeof(size_t)));
  CUDA_CHECK(cudaMalloc(&d_col_indices, nnz * sizeof(size_t)));
  CUDA_CHECK(cudaMalloc(&d_values, nnz * sizeof(REAL)));
  CUDA_CHECK(cudaMalloc(&d_x, num_rows * sizeof(REAL)));
  CUDA_CHECK(cudaMalloc(&d_y, num_rows * sizeof(REAL)));
  CUDA_CHECK(cudaMemcpy(d_row_indices, row_indices.data(), (num_rows + 1) * sizeof(size_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_col_indices, col_indices.data(), nnz * sizeof(size_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_values, values.data(), nnz * sizeof(REAL), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_x, x.data(), num_rows * sizeof(REAL), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_y, 0xff, num_rows * sizeof(REAL)));

  const long grid = ((long)num_rows + a.block - 1) / a.block;  // as upstream
  auto launch = [&](cudaStream_t s) {
    mv_csr<<<grid, a.block, 0, s>>>(num_rows, d_row_indices, d_col_indices, d_values, d_x, d_y);
  };
  // Sequential fp32 reference in the same order; only FMA contraction differs:
  // tolerance 1e-5 relative to sum |a_ij x_j| (all terms are >= 0 here anyway).
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(y.data(), d_y, num_rows * sizeof(REAL), cudaMemcpyDeviceToHost));
    for (size_t r = 0; r < num_rows; r++) {
      double want = 0, mag = 0;
      for (size_t k = row_indices[r]; k < row_indices[r + 1]; k++) {
        double t = (double)values[k] * x[col_indices[k]];
        want += t;
        mag += std::fabs(t);
      }
      if (!(std::fabs(y[r] - want) <= 1e-5 * mag + 1e-6)) return false;
    }
    return true;
  };
  char extra[64];
  snprintf(extra, sizeof extra, "\"nnz\": %zu", nnz);
  int rc = bench::run("hb_spmv_csr", a, grid, launch, verify, extra);
  cudaFree(d_row_indices); cudaFree(d_col_indices); cudaFree(d_values); cudaFree(d_x); cudaFree(d_y);
  return rc;
}
