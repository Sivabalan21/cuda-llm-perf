#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"   // timing harness (see above)

__global__ void v1(float *v2, float *v3, int v4)
{
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    const int v5   = blockDim.x * gridDim.x * 4;

    float *v6 = v3 + blockIdx.y * v5;
    float *v7 = v2 + blockIdx.y * v5;

    int lo = pos & (v4 - 1);
    int v8 = ((pos - lo) << 2) + lo;
    int v9 = v8 + v4;
    int v10 = v9 + v4;
    int v11 = v10 + v4;

    float v12 = v6[v8];
    float v13 = v6[v9];
    float v14 = v6[v10];
    float v15 = v6[v11];

    float v16;
    v16         = v12;
    v12        = v12 + v14;
    v14        = v16 - v14;
    v16         = v13;
    v13        = v13 + v15;
    v15        = v16 - v15;
    v16         = v12;
    v7[v8] = v12 + v13;
    v7[v9] = v16 - v13;
    v16         = v14;
    v7[v10] = v14 + v15;
    v7[v11] = v16 - v15;
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");
  const long n = a.n;

  if ((n & (n - 1)) != 0 || n < 4096 || n > (1L << 29)) {
    fprintf(stderr, "prog: n txt be a txt of txt in [4096, 2^29]\n");
    return 2;
  }
  const int v17 = a.block;
  if ((v17 & (v17 - 1)) != 0 || v17 < 32) {
    fprintf(stderr, "prog: --txt txt be a txt of txt >= 32\n");
    return 2;
  }
  const int v4 = (int)(n / 4);
  std::vector<float> v18(n), v19(n);
  srand(12345);
  for (long i = 0; i < n; i++) v18[i] = (float)(rand() % 1024 - 512);

  float *v20, *v21;
  CUDA_CHECK(cudaMalloc(&v20, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&v21, n * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(v20, v18.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v21, 0xff, n * sizeof(float)));

  const dim3 grid((unsigned int)(n / (4L * v17)), 1);
  auto launch = [&](cudaStream_t s) { v1<<<grid, v17, 0, s>>>(v21, v20, v4); };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(v19.data(), v21, n * sizeof(float), cudaMemcpyDeviceToHost));

    for (long pos = 0; pos < n / 4; pos++) {
      long lo = pos & (v4 - 1);
      long v8 = ((pos - lo) << 2) + lo, v9 = v8 + v4, v10 = v9 + v4, v11 = v10 + v4;
      float v12 = v18[v8], v13 = v18[v9], v14 = v18[v10], v15 = v18[v11];
      float want[4] = {(v12 + v14) + (v13 + v15), (v12 + v14) - (v13 + v15), (v12 - v14) + (v13 - v15), (v12 - v14) - (v13 - v15)};
      long v22[4] = {v8, v9, v10, v11};
      for (int k = 0; k < 4; k++)
        if (v19[v22[k]] != want[k]) {
          fprintf(stderr, "txt %ld: txt %g txt %g\n", v22[k], v19[v22[k]], want[k]);
          return false;
        }
    }
    return true;
  };
  char v23[64];
  snprintf(v23, sizeof v23, "\"txt\": %d", v4);
  int v24 = bench::run("prog", a, (long)grid.x, launch, verify, v23);
  cudaFree(v20); cudaFree(v21);
  return v24;
}
