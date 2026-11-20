// Directed Hausdorff distance max_{a in A} min_{b in B} |a-b|^2 for n points A
// against a fixed set of 512 points B: each thread scans all of B (warp-uniform
// broadcast loads), then folds its minimum into ONE global float with an
// atomicCAS-based atomic max (contended, but the CAS loop exits as soon as the
// stored value is already larger).
// Origin: HeCBench hausdorff-cuda/main.cu @ 4426c9fbdbb5e54b3776bf04a72774f8da4973b3,
// kernel computeDistance (+ helpers hd, atomic_max) (BSD-3-Clause; Copyright (c) 2020
// Argonne National Laboratory, 2020- Oak Ridge National Laboratory (Zheming Jin)).
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/public/hb_hausdorff/k.cu -o build/public/hb_hausdorff
// Run:   build/public/hb_hausdorff --n N --block B   (N = number of points in A; |B| = 512)
#include <cfloat>
#include <cmath>
#include <vector>

#include <cuda.h>  // CUDA_VERSION, used by atomic_max

#include "bench_util.cuh"
#include "../common/hecbench_util.h"

#define NUM_B 512

__host__ __device__
inline float hd (const float2 ap, const float2 bp)
{
  return (ap.x - bp.x) * (ap.x - bp.x)
       + (ap.y - bp.y) * (ap.y - bp.y);
}

__device__ __forceinline__
void atomic_max(float *address, float val)
{
  unsigned int *ptr = (unsigned int *)address;
  #if CUDA_VERSION >= 12080
  unsigned int ret = __nv_atomic_load_n(ptr, __NV_ATOMIC_RELAXED);
  #else
  unsigned int ret = *ptr;
  #endif
  while(val > __uint_as_float(ret))
  {
    unsigned int old = ret;
    if((ret = atomicCAS(ptr, old, __float_as_uint(val))) == old)
      break;
  }
}

__global__ void computeDistance(const float2* __restrict__ Apoints,
                     const float2* __restrict__ Bpoints,
                           float*  __restrict__ distance,
                     const int numA, const int numB)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= numA) return;

  float d = FLT_MAX;
  float2 p = Apoints[i];
  for (int j = 0; j < numB; j++)
  {
    float t = hd(p, Bpoints[j]);
    d = fminf(t, d);
  }

  atomic_max(distance, d);
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hb_hausdorff", "number of points in set A (|B| = 512)");
  hb::require_block_std("hb_hausdorff", a.block);
  hb::require(a.n < (1L << 31), "hb_hausdorff", "n must fit in int");
  const int numA = (int)a.n, numB = NUM_B;

  // points uniform in the unit square (as upstream); B has its own generator so it does not change with n
  std::vector<float2> A(numA), B(numB);
  hb::Rng rng_a(123), rng_b(456);
  for (int i = 0; i < numA; i++) { A[i].x = rng_a.uniform(); A[i].y = rng_a.uniform(); }
  for (int i = 0; i < numB; i++) { B[i].x = rng_b.uniform(); B[i].y = rng_b.uniform(); }

  float2 *d_A, *d_B;
  float* d_distance;
  CUDA_CHECK(cudaMalloc(&d_A, (size_t)numA * sizeof(float2)));
  CUDA_CHECK(cudaMalloc(&d_B, numB * sizeof(float2)));
  CUDA_CHECK(cudaMalloc(&d_distance, sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_A, A.data(), (size_t)numA * sizeof(float2), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, B.data(), numB * sizeof(float2), cudaMemcpyHostToDevice));
  // The result is reset before EVERY launch (4-byte memset inside the timed
  // region), so each timed launch does the same contended atomic-max work as the
  // first one. Upstream initialises to -1; all distances are >= 0, so 0.0f gives
  // the same final maximum.
  const float init = -1.f;
  CUDA_CHECK(cudaMemcpy(d_distance, &init, sizeof(float), cudaMemcpyHostToDevice));

  const long grid = ((long)numA + a.block - 1) / a.block;  // as upstream
  auto launch = [&](cudaStream_t s) {
    CUDA_CHECK(cudaMemsetAsync(d_distance, 0, sizeof(float), s));
    computeDistance<<<grid, a.block, 0, s>>>(d_A, d_B, d_distance, numA, numB);
  };
  // Full CPU reference (n * 512 distance evaluations). The GPU may contract the
  // sum of squares into an FMA: tolerance 1e-5 relative.
  auto verify = [&]() {
    float got;
    CUDA_CHECK(cudaMemcpy(&got, d_distance, sizeof(float), cudaMemcpyDeviceToHost));
    float want = -1.f;
    for (int i = 0; i < numA; i++) {
      float d = FLT_MAX;
      for (int j = 0; j < numB; j++) {
        float t = hd(A[i], B[j]);
        d = t < d ? t : d;
      }
      want = d > want ? d : want;
    }
    return bench::close_rel(got, want, 1e-5, 1e-12);
  };
  char extra[64];
  snprintf(extra, sizeof extra, "\"num_b\": %d", numB);
  int rc = bench::run("hb_hausdorff", a, grid, launch, verify, extra);
  cudaFree(d_A); cudaFree(d_B); cudaFree(d_distance);
  return rc;
}
