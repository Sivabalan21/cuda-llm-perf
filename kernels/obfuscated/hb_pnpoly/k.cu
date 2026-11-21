#include <cmath>
#include <random>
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

#define v16 600

__global__ void v17(
    int*__restrict__ v18,
    const float2*__restrict__ v19,
    const float2*__restrict__ v20,
    int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int v21 = 0;
    float2 v22 = v19[i];

    int k = v16-1;

    for (int v23=0; v23<v16; k = v23++) {
      float2 v24 = v20[v23];
      float2 v25 = v20[k];

      float v26 = (v25.x-v24.x) / (v25.y-v24.y);

      if (((v24.y>v22.y) != (v25.y>v22.y)) &&
          (v22.x < v26 * (v22.y-v24.y) + v24.x)) {
        v21 = !v21;
      }
    }

    v18[i] = v21;
  }
}

static int v27(float2 v22, const std::vector<float2>& v) {
  int v28 = 0, v29 = 0;
  int k = v16 - 1;
  for (int v23 = 0; v23 < v16; k = v23++) {
    float2 v24 = v[v23], v25 = v[k];
    float v26 = (v25.x - v24.x) / (v25.y - v24.y);
    if ((v24.y > v22.y) != (v25.y > v22.y)) {
      volatile float v30 = v26 * (v22.y - v24.y);
      if (v22.x < v30 + v24.x) v28 = !v28;
      if (v22.x < std::fma(v26, v22.y - v24.y, v24.x)) v29 = !v29;
    }
  }
  return v28 == v29 ? v28 : -1;
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");
  v1::v12("prog", a.block);
  v1::v13(a.n < (1L << 31), "prog", "n txt txt in txt");
  const int v31 = (int)a.n;

  std::default_random_engine v32(123), v33(321);
  std::normal_distribution<float> v34(0, 1), v35(0, 1);
  std::vector<float2> v19(v31), v20(v16);
  for (int i = 0; i < v31; i++) {
    v19[i].x = v34(v32);
    v19[i].y = v34(v32);
  }
  for (int i = 0; i < v16; i++) {
    float t = v35(v33) * 2.f * M_PI;
    v20[i].x = cosf(t);
    v20[i].y = sinf(t);
  }

  float2 *v36, *v37;
  int* v38;
  CUDA_CHECK(cudaMalloc(&v36, (size_t)v31 * sizeof(float2)));
  CUDA_CHECK(cudaMalloc(&v37, v16 * sizeof(float2)));
  CUDA_CHECK(cudaMalloc(&v38, (size_t)v31 * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(v36, v19.data(), (size_t)v31 * sizeof(float2), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v37, v20.data(), v16 * sizeof(float2), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v38, 0xff, (size_t)v31 * sizeof(int)));

  const long grid = ((long)v31 + a.block - 1) / a.block;
  auto launch = [&](cudaStream_t s) { v17<<<grid, a.block, 0, s>>>(v38, v36, v37, v31); };

  auto verify = [&]() {
    std::vector<int> got(v31);
    CUDA_CHECK(cudaMemcpy(got.data(), v38, (size_t)v31 * sizeof(int), cudaMemcpyDeviceToHost));
    const int v39 = v31 > (1 << 20) ? (v31 + (1 << 20) - 1) / (1 << 20) : 1;
    for (int i = 0; i < v31; i++)
      if (got[i] != 0 && got[i] != 1) return false;
    for (int i = 0; i < v31; i += v39) {
      int want = v27(v19[i], v20);
      if (want >= 0 && got[i] != want) return false;
    }
    return true;
  };
  int v40 = bench::run("prog", a, grid, launch, verify);
  cudaFree(v36); cudaFree(v37); cudaFree(v38);
  return v40;
}
