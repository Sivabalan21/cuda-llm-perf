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

#define v16  M_PI / 180.0
#define v17  180.0 / M_PI
#define v18   6371.0

__global__ void v19(
  const double4 *__restrict__ v20,
        double*__restrict__ v21,
  const int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    auto v22 = v20[i].x * v16;
    auto v23 = v20[i].y * v16;
    auto v24 = v20[i].z * v16;
    auto v25 = v20[i].w * v16;

    auto x        = (v25 - v23) / 2.0;
    auto y        = (v24 - v22) / 2.0;
    auto v26 = sin(y) * sin(y);
    auto v27 = sin(x) * sin(x);
    auto v28    = cos(v22) * cos(v24);
    v21[i] = 2.0 * v18 * asin(sqrt(v26 + v27 * v28));
  }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");
  v1::v12("prog", a.block);
  v1::v13(a.n < (1L << 31), "prog", "n txt txt in txt");
  const int n = (int)a.n;

  std::vector<double4> v29(n);
  std::vector<double> v30(n);
  v1::v2 v31(123);
  double v32[6][2];
  for (int v33 = 0; v33 < 6; v33++) {
    v32[v33][0] = v31.v6() * 180.0 - 90.0;
    v32[v33][1] = v31.v6() * 360.0 - 180.0;
  }
  for (int i = 0; i < n; i++) {
    int v33 = (int)((long)i * 6 / n);
    v29[i].x = v31.v6() * 180.0 - 90.0;
    v29[i].y = v31.v6() * 360.0 - 180.0;
    v29[i].z = v32[v33][0];
    v29[i].w = v32[v33][1];
  }

  double4* v34;
  double* v35;
  CUDA_CHECK(cudaMalloc(&v34, (size_t)n * sizeof(double4)));
  CUDA_CHECK(cudaMalloc(&v35, (size_t)n * sizeof(double)));
  CUDA_CHECK(cudaMemcpy(v34, v29.data(), (size_t)n * sizeof(double4), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v35, 0xff, (size_t)n * sizeof(double)));

  const long grid = ((long)n + a.block - 1) / a.block;
  auto launch = [&](cudaStream_t s) { v19<<<grid, a.block, 0, s>>>(v34, v35, n); };

  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(v30.data(), v35, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++) {
      double v22 = v29[i].x * v16, v23 = v29[i].y * v16;
      double v24 = v29[i].z * v16, v25 = v29[i].w * v16;
      double x = (v25 - v23) / 2.0, y = (v24 - v22) / 2.0;
      double want = 2.0 * v18 *
                    std::asin(std::sqrt(std::sin(y) * std::sin(y) + std::sin(x) * std::sin(x) * (std::cos(v22) * std::cos(v24))));
      if (!bench::close_rel(v30[i], want, 1e-9, 1e-6)) return false;
    }
    return true;
  };
  int v36 = bench::run("prog", a, grid, launch, verify);
  cudaFree(v34); cudaFree(v35);
  return v36;
}
