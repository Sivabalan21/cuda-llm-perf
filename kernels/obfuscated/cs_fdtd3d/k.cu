#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"   // timing harness (see above)

#define v1    32
#define v2 16

#include <cooperative_groups.h>

namespace cg = cooperative_groups;

#define v3 4

__constant__ float v4[v3 + 1];

__global__ void v5(float *v6, const float *v7, const int v8, const int v9, const int v10)
{
    bool      v11 = true;
    bool      v12 = true;
    const int v13  = blockIdx.x * blockDim.x + threadIdx.x;
    const int v14  = blockIdx.y * blockDim.y + threadIdx.y;
    const int v15  = threadIdx.x;
    const int v16  = threadIdx.y;
    const int v17  = blockDim.x;
    const int v18  = blockDim.y;

    cg::thread_block v19 = cg::this_thread_block();
    __shared__ float v20[v2 + 2 * v3][v1 + 2 * v3];

    const int v21 = v8 + 2 * v3;
    const int v22 = v21 * (v9 + 2 * v3);

    int v23  = 0;
    int v24 = 0;

    v23 += v3 * v21 + v3;

    v23 += v14 * v21 + v13;

    float v25[v3];
    float v26[v3];
    float v27;

    const int v28 = v15 + v3;
    const int v29 = v16 + v3;

    if ((v13 >= v8 + v3) || (v14 >= v9 + v3))
        v11 = false;

    if ((v13 >= v8) || (v14 >= v9))
        v12 = false;

    for (int i = v3 - 2; i >= 0; i--) {
        if (v11)
            v26[i] = v7[v23];

        v23 += v22;
    }

    if (v11)
        v27 = v7[v23];

    v24 = v23;
    v23 += v22;

    for (int i = 0; i < v3; i++) {
        if (v11)
            v25[i] = v7[v23];

        v23 += v22;
    }

#pragma unroll 9

    for (int v30 = 0; v30 < v10; v30++) {

        for (int i = v3 - 1; i > 0; i--)
            v26[i] = v26[i - 1];

        v26[0] = v27;
        v27   = v25[0];
#pragma unroll 4

        for (int i = 0; i < v3 - 1; i++)
            v25[i] = v25[i + 1];

        if (v11)
            v25[v3 - 1] = v7[v23];

        v23 += v22;
        v24 += v22;
        cg::sync(v19);

        if (v16 < v3) {
            v20[v16][v28]                  = v7[v24 - v3 * v21];
            v20[v16 + v18 + v3][v28] = v7[v24 + v18 * v21];
        }

        if (v15 < v3) {
            v20[v29][v15]                  = v7[v24 - v3];
            v20[v29][v15 + v17 + v3] = v7[v24 + v17];
        }

        v20[v29][v28] = v27;
        cg::sync(v19);

        float v31 = v4[0] * v27;
#pragma unroll 4

        for (int i = 1; i <= v3; i++) {
            v31 += v4[i]
                   * (v25[i - 1] + v26[i - 1] + v20[v29 - i][v28] + v20[v29 + i][v28] + v20[v29][v28 - i]
                      + v20[v29][v28 + i]);
        }

        if (v12)
            v6[v24] = v31;
    }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");

  const int v32 = a.block / v1;
  if (a.block % v1 != 0 || v32 < v3 || v32 > v2) {
    fprintf(stderr, "prog: --txt txt be 128, 256 or 512\n");
    return 2;
  }
  if (a.n % 32 != 0 || a.n > 1024) {
    fprintf(stderr, "prog: n txt be a txt of 32 txt <= 1024\n");
    return 2;
  }
  const int v8 = (int)a.n, v9 = (int)a.n, v10 = (int)a.n;
  const int v33 = v8 + 2 * v3, v34 = v9 + 2 * v3, v35 = v10 + 2 * v3;
  const size_t v36 = (size_t)v33 * v34 * v35;
  const int v37 = (128 / sizeof(float)) - v3;
  const size_t v38 = v36 + v37;

  std::vector<float> v39(v36), v40(v36);
  srand(0);
  for (size_t i = 0; i < v36; i++) v39[i] = (float)rand() / (float)RAND_MAX;
  float v41[v3 + 1];
  for (int i = 0; i <= v3; i++) v41[i] = 0.1f;

  float *v42, *v43;
  CUDA_CHECK(cudaMalloc(&v42, v38 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&v43, v38 * sizeof(float)));
  CUDA_CHECK(cudaMemset(v42, 0, v38 * sizeof(float)));
  CUDA_CHECK(cudaMemset(v43, 0xff, v38 * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(v42 + v37, v39.data(), v36 * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpyToSymbol(v4, v41, (v3 + 1) * sizeof(float)));
  float* v44 = v42 + v37;
  float* v45 = v43 + v37;

  const dim3 v46(v1, v32);
  const dim3 v47((v8 + v46.x - 1) / v46.x, (v9 + v46.y - 1) / v46.y);
  auto launch = [&](cudaStream_t s) {
    v5<<<v47, v46, 0, s>>>(v45, v44, v8, v9, v10);
  };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(v40.data(), v45, v36 * sizeof(float), cudaMemcpyDeviceToHost));

    const size_t v48 = v33, v49 = (size_t)v33 * v34;
    for (int z = 0; z < v10; z++)
      for (int y = 0; y < v9; y++)
        for (int x = 0; x < v8; x++) {
          const size_t v50 = (size_t)(z + v3) * v49 + (size_t)(y + v3) * v48 + (x + v3);
          double want = (double)v41[0] * v39[v50];
          for (int i = 1; i <= v3; i++)
            want += (double)v41[i] * ((double)v39[v50 + i * v49] + v39[v50 - i * v49] + v39[v50 + i * v48] +
                                        v39[v50 - i * v48] + v39[v50 + i] + v39[v50 - i]);
          if (!bench::close_rel(v40[v50], want, 1e-5, 1e-6)) {
            fprintf(stderr, "(%d,%d,%d): txt %.7g txt %.7g\n", x, y, z, v40[v50], want);
            return false;
          }
        }
    return true;
  };
  char v51[96];
  snprintf(v51, sizeof v51, "\"txt\": %u, \"txt\": %u, \"txt\": %u, \"txt\": %u", v46.x,
           v46.y, v47.x, v47.y);
  int v52 = bench::run("prog", a, (long)v47.x * v47.y, launch, verify, v51);
  cudaFree(v42); cudaFree(v43);
  return v52;
}
