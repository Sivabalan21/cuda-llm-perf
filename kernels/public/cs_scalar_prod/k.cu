// Batched dot products: d_C[v] = sum_k A[v*4096 + k] * B[v*4096 + k] for v = 0..n-1.
// One block per vector pair (grid-stride over vectors, 128 blocks as upstream); ACCUM_N = 1024
// strided per-thread accumulators in shared memory, then a shared-memory tree reduction.
// Origin: NVIDIA/cuda-samples cpp/2_Concepts_and_Techniques/scalarProd/scalarProd_kernel.cuh @ 0ec046d5e99d7214cc8e9fbac2cc1e66f3019878, kernel scalarProdGPU (BSD-3-Clause)
// Kernel code copied unchanged; the host code is new (ELEMENT_N = 4096 as upstream, VECTOR_N = --n).
// Build: nvcc -O3 -arch=sm_75 -Xptxas -v -I harness kernels/public/cs_scalar_prod/k.cu -o build/kernels/cs_scalar_prod
// Run:   build/kernels/cs_scalar_prod --n N --block B   (N = number of vector pairs, each 4096 floats)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"

// ---- begin upstream code (scalarProd_kernel.cuh lines 28-97) ----
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

///////////////////////////////////////////////////////////////////////////////
// On G80-class hardware 24-bit multiplication takes 4 clocks per warp
// (the same as for floating point  multiplication and addition),
// whereas full 32-bit multiplication takes 16 clocks per warp.
// So if integer multiplication operands are  guaranteed to fit into 24 bits
// (always lie within [-8M, 8M - 1] range in signed case),
// explicit 24-bit multiplication is preferred for performance.
///////////////////////////////////////////////////////////////////////////////
#define IMUL(a, b) __mul24(a, b)

///////////////////////////////////////////////////////////////////////////////
// Calculate scalar products of VectorN vectors of ElementN elements on GPU
// Parameters restrictions:
// 1) ElementN is strongly preferred to be a multiple of warp size to
//    meet alignment constraints of memory coalescing.
// 2) ACCUM_N must be a power of two.
///////////////////////////////////////////////////////////////////////////////
#define ACCUM_N 1024
__global__ void scalarProdGPU(float *d_C, float *d_A, float *d_B, int vectorN, int elementN)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    // Accumulators cache
    __shared__ float accumResult[ACCUM_N];

    ////////////////////////////////////////////////////////////////////////////
    // Cycle through every pair of vectors,
    // taking into account that vector counts can be different
    // from total number of thread blocks
    ////////////////////////////////////////////////////////////////////////////
    for (int vec = blockIdx.x; vec < vectorN; vec += gridDim.x) {
        int vectorBase = IMUL(elementN, vec);
        int vectorEnd  = vectorBase + elementN;

        ////////////////////////////////////////////////////////////////////////
        // Each accumulator cycles through vectors with
        // stride equal to number of total number of accumulators ACCUM_N
        // At this stage ACCUM_N is only preferred be a multiple of warp size
        // to meet memory coalescing alignment constraints.
        ////////////////////////////////////////////////////////////////////////
        for (int iAccum = threadIdx.x; iAccum < ACCUM_N; iAccum += blockDim.x) {
            float sum = 0;

            for (int pos = vectorBase + iAccum; pos < vectorEnd; pos += ACCUM_N)
                sum += d_A[pos] * d_B[pos];

            accumResult[iAccum] = sum;
        }

        ////////////////////////////////////////////////////////////////////////
        // Perform tree-like reduction of accumulators' results.
        // ACCUM_N has to be power of two at this stage
        ////////////////////////////////////////////////////////////////////////
        for (int stride = ACCUM_N / 2; stride > 0; stride >>= 1) {
            cg::sync(cta);

            for (int iAccum = threadIdx.x; iAccum < stride; iAccum += blockDim.x)
                accumResult[iAccum] += accumResult[stride + iAccum];
        }

        cg::sync(cta);

        if (threadIdx.x == 0)
            d_C[vec] = accumResult[0];
    }
}
// ---- end upstream code ----

static const int ELEMENT_N = 4096;  // upstream scalarProd.cu: elements per vector
static const long GRID = 128;       // upstream launch: scalarProdGPU<<<128, 256>>>

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "cs_scalar_prod", "number of vector pairs (each vector has 4096 floats)");
  // IMUL(elementN, vec) = __mul24: operands must fit in 24 bits and the int product
  // vectorN * elementN must not overflow -> vectorN <= 2^19 - 1
  if (a.n >= (1L << 19)) { fprintf(stderr, "cs_scalar_prod: n must be < 2^19\n"); return 2; }
  const int vectorN = (int)a.n;
  const size_t data_n = (size_t)vectorN * ELEMENT_N;

  std::vector<float> hA(data_n), hB(data_n), hC(vectorN);
  srand(12345);  // fixed seed; upstream uses RandFloat(0.0f, 1.0f)
  for (size_t i = 0; i < data_n; i++) {
    hA[i] = (float)rand() / (float)RAND_MAX;
    hB[i] = (float)rand() / (float)RAND_MAX;
  }
  float *d_A, *d_B, *d_C;
  CUDA_CHECK(cudaMalloc(&d_A, data_n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_B, data_n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_C, vectorN * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_A, hA.data(), data_n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, hB.data(), data_n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_C, 0xff, vectorN * sizeof(float)));  // NaN until written

  const int threads = a.block;  // any blockDim works: loops stride by blockDim.x over ACCUM_N
  auto launch = [&](cudaStream_t s) {
    scalarProdGPU<<<GRID, threads, 0, s>>>(d_C, d_A, d_B, vectorN, ELEMENT_N);
  };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(hC.data(), d_C, vectorN * sizeof(float), cudaMemcpyDeviceToHost));
    // Inputs are in [0, 1], so every product is >= 0 and the float sum (4 terms per
    // accumulator + a 10-level tree) has relative error <~ 15 * 2^-24 = 1e-6; allow 1e-5.
    for (int v = 0; v < vectorN; v++) {
      double want = 0;
      for (int k = 0; k < ELEMENT_N; k++)
        want += (double)hA[(size_t)v * ELEMENT_N + k] * hB[(size_t)v * ELEMENT_N + k];
      if (!bench::close_rel(hC[v], want, 1e-5, 1e-6)) {
        fprintf(stderr, "vector %d: got %.8g want %.8g\n", v, hC[v], want);
        return false;
      }
    }
    return true;
  };
  char extra[64];
  snprintf(extra, sizeof extra, "\"element_n\": %d", ELEMENT_N);
  int rc = bench::run("cs_scalar_prod", a, GRID, launch, verify, extra);
  cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
  return rc;
}
