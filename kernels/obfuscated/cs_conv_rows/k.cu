#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"   // timing harness (see above)

namespace cg = cooperative_groups;

#define v1 8
#define v2 (2 * v1 + 1)

__constant__ float v3[v2];

#define v4   16

#define v5 8
#define v6   1

template <int v7>
__global__ void v8(float *v9, float *v10, int v11, int v12, int v13)
{

    cg::thread_block v14 = cg::this_thread_block();
    __shared__ float v15[v7][(v5 + 2 * v6) * v4];

    const int v16 = (blockIdx.x * v5 - v6) * v4 + threadIdx.x;
    const int v17 = blockIdx.y * v7 + threadIdx.y;

    v10 += v17 * v13 + v16;
    v9 += v17 * v13 + v16;

#pragma unroll

    for (int i = v6; i < v6 + v5; i++) {
        v15[threadIdx.y][threadIdx.x + i * v4] = v10[i * v4];
    }

#pragma unroll

    for (int i = 0; i < v6; i++) {
        v15[threadIdx.y][threadIdx.x + i * v4] =
            (v16 >= -i * v4) ? v10[i * v4] : 0;
    }

#pragma unroll

    for (int i = v6 + v5; i < v6 + v5 + v6; i++) {
        v15[threadIdx.y][threadIdx.x + i * v4] =
            (v11 - v16 > i * v4) ? v10[i * v4] : 0;
    }

    cg::sync(v14);
#pragma unroll

    for (int i = v6; i < v6 + v5; i++) {
        float sum = 0;

#pragma unroll

        for (int v18 = -v1; v18 <= v1; v18++) {
            sum += v3[v1 - v18] * v15[threadIdx.y][threadIdx.x + i * v4 + v18];
        }

        v9[i * v4] = sum;
    }
}

template <int v19>
static void v20(dim3 grid, cudaStream_t s, float* v9, float* v10, int v21, int v22) {
  v8<v19><<<grid, dim3(v4, v19), 0, s>>>(v9, v10, v21, v22, v21);
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");

  const int v19 = a.block / v4;
  if (a.block % v4 != 0 || (v19 != 4 && v19 != 8 && v19 != 16 && v19 != 32 && v19 != 64)) {
    fprintf(stderr, "prog: --txt txt be 64, 128, 256, 512 or 1024\n");
    return 2;
  }
  if (a.n % (v5 * v4) != 0 || a.n % 64 != 0 || a.n > 32768) {
    fprintf(stderr, "prog: n txt be a txt of 128 txt <= 32768\n");
    return 2;
  }
  const int v21 = (int)a.n, v22 = (int)a.n;
  const size_t v23 = (size_t)v21 * v22;
  std::vector<float> v24(v2), v25(v23), v26(v23);
  srand(200);
  for (int i = 0; i < v2; i++) v24[i] = (float)(rand() % 16);
  for (size_t i = 0; i < v23; i++) v25[i] = (float)(rand() % 16);

  float *v27, *v28;
  CUDA_CHECK(cudaMalloc(&v27, v23 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&v28, v23 * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(v27, v25.data(), v23 * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v28, 0xff, v23 * sizeof(float)));
  CUDA_CHECK(cudaMemcpyToSymbol(v3, v24.data(), v2 * sizeof(float)));

  const dim3 grid(v21 / (v5 * v4), v22 / v19);
  auto launch = [&](cudaStream_t s) {
    switch (v19) {
      case 4:  v20<4>(grid, s, v28, v27, v21, v22); break;
      case 8:  v20<8>(grid, s, v28, v27, v21, v22); break;
      case 16: v20<16>(grid, s, v28, v27, v21, v22); break;
      case 32: v20<32>(grid, s, v28, v27, v21, v22); break;
      case 64: v20<64>(grid, s, v28, v27, v21, v22); break;
    }
  };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(v26.data(), v28, v23 * sizeof(float), cudaMemcpyDeviceToHost));

    for (int y = 0; y < v22; y++)
      for (int x = 0; x < v21; x++) {
        float sum = 0;
        for (int k = -v1; k <= v1; k++) {
          int d = x + k;
          if (d >= 0 && d < v21) sum += v25[(size_t)y * v21 + d] * v24[v1 - k];
        }
        if (v26[(size_t)y * v21 + x] != sum) {
          fprintf(stderr, "(%d,%d): txt %g txt %g\n", x, y, v26[(size_t)y * v21 + x], sum);
          return false;
        }
      }
    return true;
  };
  char v29[96];
  snprintf(v29, sizeof v29, "\"txt\": %d, \"txt\": %d, \"txt\": %u, \"txt\": %u",
           v4, v19, grid.x, grid.y);
  int v30 = bench::run("prog", a, (long)grid.x * grid.y, launch, verify, v29);
  cudaFree(v27); cudaFree(v28);
  return v30;
}
