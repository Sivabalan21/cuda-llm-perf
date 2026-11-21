#include <algorithm>
#include <cmath>
#include <vector>

#include "bench_util.cuh"   // timing harness (see above)

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

namespace v1 {

struct v2 {
  uint64_t s;
  explicit v2(uint64_t v3) : s(v3) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  uint32_t v4() { return (uint32_t)(next() >> 32); }

  float v5() { return (float)(next() >> 40) * (1.0f / 16777216.0f); }

  float v5(float lo, float hi) { return lo + (hi - lo) * v5(); }
  double v6() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }

  uint64_t v7(uint64_t n) { return next() % n; }
};

inline dim3 v8(int v9) {
  switch (v9) {
    case 64: return dim3(8, 8);
    case 128: return dim3(16, 8);
    case 256: return dim3(16, 16);
    case 512: return dim3(32, 16);
    case 1024: return dim3(32, 32);
    default: return dim3(0, 0);
  }
}

inline void v10(const char* name, int block, const int* v11, int n) {
  for (int i = 0; i < n; i++)
    if (v11[i] == block) return;
  fprintf(stderr, "%s: --txt %d txt txt; txt:", name, block);
  for (int i = 0; i < n; i++) fprintf(stderr, " %d", v11[i]);
  fprintf(stderr, "\n");
  std::exit(2);
}

inline void v12(const char* name, int block) {
  static const int k[] = {64, 128, 256, 512, 1024};
  v10(name, block, k, 5);
}

inline void v13(bool v14, const char* name, const char* v15) {
  if (!v14) {
    fprintf(stderr, "%s: %s\n", name, v15);
    std::exit(2);
  }
}

}

#define v16 784

__global__ void v17(const int v18, const int v19,
              const float* v20, float* v21)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= v18) return;
  float v22 = v20[i * v19];
  for (int v23 = 0; v23 < v19; v23++) {
    v22 = max(v22, v20[i * v19 + v23]);
  }
  float sum = 0;
  for (int v23 = 0; v23 < v19; v23++) {
    sum += expf(v20[i * v19 + v23] - v22);
  }
  for (int v23 = 0; v23 < v19; v23++) {
    v21[i * v19 + v23] = expf(v20[i * v19 + v23] - v22) / sum;
  }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");
  v1::v12("prog", a.block);
  v1::v13(a.n * (long)v16 < (1L << 31), "prog", "n * 784 txt txt in txt");
  const int v18 = (int)a.n;
  const int v19 = v16;
  const size_t v24 = (size_t)v18 * v19;

  std::vector<float> v25(v24), out(v24);
  v1::v2 v26(2);
  for (size_t i = 0; i < v24; i++) v25[i] = (float)(v26.v4() % 13);

  float *v27, *v28;
  CUDA_CHECK(cudaMalloc(&v27, v24 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&v28, v24 * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(v27, v25.data(), v24 * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v28, 0xff, v24 * sizeof(float)));

  const long grid = ((long)v18 + a.block - 1) / a.block;
  auto launch = [&](cudaStream_t s) {
    v17<<<grid, a.block, 0, s>>>(v18, v19, v27, v28);
  };

  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(out.data(), v28, v24 * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < v18; i++) {
      const float* x = &v25[(size_t)i * v19];
      double m = x[0];
      for (int v23 = 0; v23 < v19; v23++) m = std::max(m, (double)x[v23]);
      double sum = 0;
      for (int v23 = 0; v23 < v19; v23++) sum += std::exp((double)x[v23] - m);
      for (int v23 = 0; v23 < v19; v23++) {
        double want = std::exp((double)x[v23] - m) / sum;
        if (!bench::close_rel(out[(size_t)i * v19 + v23], want, 1e-4, 1e-6)) return false;
      }
    }
    return true;
  };
  char v29[64];
  snprintf(v29, sizeof v29, "\"txt\": %d", v19);
  int v30 = bench::run("prog", a, grid, launch, verify, v29);
  cudaFree(v27); cudaFree(v28);
  return v30;
}
