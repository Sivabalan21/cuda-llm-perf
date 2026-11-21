#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"   // timing harness (see above)

#include <cooperative_groups.h>

namespace cg = cooperative_groups;

#define v1(a, b) __mul24(a, b)

#define v2 1024
__global__ void v3(float *v4, float *v5, float *v6, int v7, int v8)
{

    cg::thread_block v9 = cg::this_thread_block();

    __shared__ float v10[v2];

    for (int v11 = blockIdx.x; v11 < v7; v11 += gridDim.x) {
        int v12 = v1(v8, v11);
        int v13  = v12 + v8;

        for (int v14 = threadIdx.x; v14 < v2; v14 += blockDim.x) {
            float sum = 0;

            for (int pos = v12 + v14; pos < v13; pos += v2)
                sum += v5[pos] * v6[pos];

            v10[v14] = sum;
        }

        for (int v15 = v2 / 2; v15 > 0; v15 >>= 1) {
            cg::sync(v9);

            for (int v14 = threadIdx.x; v14 < v15; v14 += blockDim.x)
                v10[v14] += v10[v15 + v14];
        }

        cg::sync(v9);

        if (threadIdx.x == 0)
            v4[v11] = v10[0];
    }
}

static const int v16 = 4096;
static const long v17 = 128;

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");

  if (a.n >= (1L << 19)) { fprintf(stderr, "prog: n txt be < 2^19\n"); return 2; }
  const int v7 = (int)a.n;
  const size_t v18 = (size_t)v7 * v16;

  std::vector<float> v19(v18), v20(v18), v21(v7);
  srand(12345);
  for (size_t i = 0; i < v18; i++) {
    v19[i] = (float)rand() / (float)RAND_MAX;
    v20[i] = (float)rand() / (float)RAND_MAX;
  }
  float *v5, *v6, *v4;
  CUDA_CHECK(cudaMalloc(&v5, v18 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&v6, v18 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&v4, v7 * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(v5, v19.data(), v18 * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v6, v20.data(), v18 * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v4, 0xff, v7 * sizeof(float)));

  const int v22 = a.block;
  auto launch = [&](cudaStream_t s) {
    v3<<<v17, v22, 0, s>>>(v4, v5, v6, v7, v16);
  };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(v21.data(), v4, v7 * sizeof(float), cudaMemcpyDeviceToHost));

    for (int v = 0; v < v7; v++) {
      double want = 0;
      for (int k = 0; k < v16; k++)
        want += (double)v19[(size_t)v * v16 + k] * v20[(size_t)v * v16 + k];
      if (!bench::close_rel(v21[v], want, 1e-5, 1e-6)) {
        fprintf(stderr, "txt %d: txt %.8g txt %.8g\n", v, v21[v], want);
        return false;
      }
    }
    return true;
  };
  char v23[64];
  snprintf(v23, sizeof v23, "\"txt\": %d", v16);
  int v24 = bench::run("prog", a, v17, launch, verify, v23);
  cudaFree(v5); cudaFree(v6); cudaFree(v4);
  return v24;
}
