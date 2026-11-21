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

#define v16 float

__global__ void v17(const size_t v18,
                       const size_t *v19,
                       const size_t *v20,
                       const v16 *v21,
                       const v16 *x,
                             v16 *y)
{
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < v18) {
    size_t v22 = v19[i];
    size_t v23 = v19[i+1];

    v16 v24 = 0;
    for(size_t n = v22; n < v23; n++){
      v24 += v21[n] * x[v20[n]];
    }
    y[i] = v24;
  }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");
  v1::v12("prog", a.block);
  v1::v13(a.n < (1L << 31), "prog", "n txt txt in txt");
  const size_t v18 = (size_t)a.n;

  v1::v2 v25(4096);
  std::vector<size_t> v19(v18 + 1);
  v19[0] = 0;
  for (size_t r = 0; r < v18; r++) v19[r + 1] = v19[r] + 16 + v25.v7(33);
  const size_t v26 = v19[v18];
  std::vector<size_t> v20(v26);
  std::vector<v16> v21(v26), x(v18), y(v18);
  for (size_t r = 0; r < v18; r++) {
    for (size_t k = v19[r]; k < v19[r + 1]; k++) v20[k] = v25.v7(v18);
    std::sort(v20.begin() + v19[r], v20.begin() + v19[r + 1]);
  }
  for (size_t k = 0; k < v26; k++) v21[k] = v25.v5(1.f, 2.f);
  for (size_t r = 0; r < v18; r++) x[r] = v25.v5();

  size_t *v27, *v28;
  v16 *v29, *v30, *v31;
  CUDA_CHECK(cudaMalloc(&v27, (v18 + 1) * sizeof(size_t)));
  CUDA_CHECK(cudaMalloc(&v28, v26 * sizeof(size_t)));
  CUDA_CHECK(cudaMalloc(&v29, v26 * sizeof(v16)));
  CUDA_CHECK(cudaMalloc(&v30, v18 * sizeof(v16)));
  CUDA_CHECK(cudaMalloc(&v31, v18 * sizeof(v16)));
  CUDA_CHECK(cudaMemcpy(v27, v19.data(), (v18 + 1) * sizeof(size_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v28, v20.data(), v26 * sizeof(size_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v29, v21.data(), v26 * sizeof(v16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v30, x.data(), v18 * sizeof(v16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v31, 0xff, v18 * sizeof(v16)));

  const long grid = ((long)v18 + a.block - 1) / a.block;
  auto launch = [&](cudaStream_t s) {
    v17<<<grid, a.block, 0, s>>>(v18, v27, v28, v29, v30, v31);
  };

  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(y.data(), v31, v18 * sizeof(v16), cudaMemcpyDeviceToHost));
    for (size_t r = 0; r < v18; r++) {
      double want = 0, v32 = 0;
      for (size_t k = v19[r]; k < v19[r + 1]; k++) {
        double t = (double)v21[k] * x[v20[k]];
        want += t;
        v32 += std::fabs(t);
      }
      if (!(std::fabs(y[r] - want) <= 1e-5 * v32 + 1e-6)) return false;
    }
    return true;
  };
  char v33[64];
  snprintf(v33, sizeof v33, "\"txt\": %zu", v26);
  int v34 = bench::run("prog", a, grid, launch, verify, v33);
  cudaFree(v27); cudaFree(v28); cudaFree(v29); cudaFree(v30); cudaFree(v31);
  return v34;
}
