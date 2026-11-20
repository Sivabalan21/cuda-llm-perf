// One Jacobi iteration for Ax = b, one warp per row (coalesced row reads, __shfl_down_sync reduction).
// Origin: kernels/own_coursework/solve.cu, kernel jacobi_iteration (unchanged); launch config as in the assignment (one warp per row).
// The input file of the assignment is replaced by a generated diagonally dominant
// system in the same layout (A row-major with zero diagonal, separate diag[]).
// ONE Jacobi iteration is timed (not the convergence loop).
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/novel/jacobi_warp/k.cu -o build/novel/jacobi_warp
// Run:   build/novel/jacobi_warp --n N --block B   (N = number of unknowns; A is N x N floats)
#include <cmath>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"

// one Jacobi iteration, one warp per row
__global__ void jacobi_iteration(const float *__restrict__ A,
                                 const float *__restrict__ diag,
                                 const float *__restrict__ b,
                                 const float *__restrict__ x_old,
                                 float *__restrict__ x_new,
                                 int n, float err, int *not_done)
{
    const int lane        = threadIdx.x & 31;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int warps_total = (gridDim.x * blockDim.x) >> 5;

    for (int row = warp_global; row < n; row += warps_total) {
        const float *Arow = A + (size_t)row * n;

        float sum = 0.0f;
        for (int j = lane; j < n; j += 32)
            sum += Arow[j] * x_old[j];

        // warp reduction
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, offset);

        if (lane == 0) {
            float xn = (b[row] - sum) / diag[row];
            x_new[row] = xn;
            float rel = fabsf((xn - x_old[row]) / xn);
            if (rel > err) *not_done = 1;
        }
    }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "jacobi_warp", "number of unknowns (A is N x N floats)");
  const int n = (int)a.n;
  const size_t nn = (size_t)n * n;
  std::vector<float> A(nn), diag(n), b(n), x(n), xnew(n);
  srand(12345);
  auto urand = []() { return (float)rand() / (float)RAND_MAX; };
  for (int i = 0; i < n; i++) {
    float off = 0.0f;
    for (int j = 0; j < n; j++) {
      float v = (j == i) ? 0.0f : 2.0f * urand() - 1.0f;  // off-diagonal in [-1, 1]
      A[(size_t)i * n + j] = v;
      off += fabsf(v);
    }
    diag[i] = off + 1.0f + urand();                     // strictly diagonally dominant
    b[i] = 20.0f * urand() - 10.0f;
    x[i] = 2.0f * urand() - 1.0f;
  }
  const float err = 1e-6f;

  float *d_A, *d_diag, *d_b, *d_x0, *d_x1;
  int* d_not_done;
  CUDA_CHECK(cudaMalloc(&d_A, nn * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_diag, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_x0, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_x1, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_not_done, sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_A, A.data(), nn * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_diag, diag.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, b.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_x0, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_x1, 0, n * sizeof(float)));
  CUDA_CHECK(cudaMemset(d_not_done, 0, sizeof(int)));

  const int threads = a.block;
  const long blocks = ((long)n * 32 + threads - 1) / threads;
  auto launch = [&](cudaStream_t s) {
    jacobi_iteration<<<blocks, threads, 0, s>>>(d_A, d_diag, d_b, d_x0, d_x1, n, err, d_not_done);
  };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(xnew.data(), d_x1, n * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++) {
      double s = 0, sabs = 0;
      for (int j = 0; j < n; j++) {
        double t = (double)A[(size_t)i * n + j] * x[j];
        s += t;
        sabs += fabs(t);
      }
      double want = (b[i] - s) / diag[i];
      double scale = (fabs(b[i]) + sabs) / fabs(diag[i]);  // float rounding error bound ~ n*eps*scale
      if (fabs(xnew[i] - want) > 1e-3 * scale) return false;
    }
    return true;
  };
  int rc = bench::run("jacobi_warp", a, blocks, launch, verify);
  cudaFree(d_A); cudaFree(d_diag); cudaFree(d_b); cudaFree(d_x0); cudaFree(d_x1); cudaFree(d_not_done);
  return rc;
}
