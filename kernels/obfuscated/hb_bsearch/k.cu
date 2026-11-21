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

#ifndef v16
#define v16 float
#endif

template <typename v17>
__global__ void v18(const v17* __restrict__ v19,
           const v17* __restrict__ v20,
            size_t* __restrict__ v21,
           const size_t v22,
           const size_t n)
{
  size_t i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= v22) return;
  v17 z = v20[i];
  size_t v23 = 0;
  size_t v24 = n;
  while (v24 - v23 > 1) {
    size_t v25 = v23 + (v24 - v23)/2;
    if (z < v19[v25])
      v24 = v25;
    else
      v23 = v25;
  }
  v21[i] = v23;
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");
  v1::v12("prog", a.block);
  v1::v13(a.n >= 2 && a.n <= (1L << 24), "prog", "n txt be in [2, 2^24] (txt txt i txt txt txt)");
  const size_t v26 = (size_t)a.n;
  const size_t v22 = 2 * v26;
  const size_t v27 = v26 - 1;

  std::vector<v16> v28(v26), v29(v22);
  std::vector<size_t> v30(v22);
  for (size_t i = 0; i < v26; i++) v28[i] = (v16)i;
  v1::v2 v31(2);
  for (size_t i = 0; i < v22; i++) v29[i] = (v16)v31.v7(v27);

  v16 *v32, *v33;
  size_t* v34;
  CUDA_CHECK(cudaMalloc(&v32, sizeof(v16) * v26));
  CUDA_CHECK(cudaMalloc(&v33, sizeof(v16) * v22));
  CUDA_CHECK(cudaMalloc(&v34, sizeof(size_t) * v22));
  CUDA_CHECK(cudaMemcpy(v32, v28.data(), sizeof(v16) * v26, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v33, v29.data(), sizeof(v16) * v22, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v34, 0xff, sizeof(size_t) * v22));

  const long grid = ((long)v22 + a.block - 1) / a.block;
  auto launch = [&](cudaStream_t s) {
    v18<v16><<<grid, a.block, 0, s>>>(v32, v33, v34, v22, v27);
  };

  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(v30.data(), v34, sizeof(size_t) * v22, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < v22; i++) {
      size_t v23 = 0, v24 = v27;
      while (v24 - v23 > 1) {
        size_t v25 = v23 + (v24 - v23) / 2;
        if (v29[i] < v28[v25]) v24 = v25; else v23 = v25;
      }
      if (v30[i] != v23) return false;
    }
    return true;
  };
  int v35 = bench::run("prog", a, grid, launch, verify);
  cudaFree(v32); cudaFree(v33); cudaFree(v34);
  return v35;
}
