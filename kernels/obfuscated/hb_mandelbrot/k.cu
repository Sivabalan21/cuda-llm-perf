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

constexpr int v16 = 100;

typedef struct {
	float v17;
	float v18;
} v19;

struct v20 {
  int v21;
  int v22;
  int v23;

  v20(int v24, int v25, int v16)
      : v21(v24),
        v22(v25),
        v23(v16) { }

  __host__
  int v24() const { return v21; }
  __host__
  int v25() const { return v22; }
  __host__
  int v16() const { return v23; }

  __host__ __device__
  float v26(int i) const { return -1.5f + (i * (2.0f / v21)); }

  __host__ __device__
  float v27(int i) const { return -1.0f + (i * (2.0f / v22)); }

  __host__ __device__
  int v28(const v19& v29) const {
    int v30 = 0;
    v19 z = {0, 0};
    for (int i = 0; i < v23; ++i) {
      auto r = z.v17;
      auto v31 = z.v18;

      if (((r * r) + (v31 * v31)) >= 4.0f) {
        break;
      }

      z.v17 = r*r-v31*v31 + v29.v17;
      z.v18 = 2*r*v31 + v29.v18;

      v30++;
    }
    return v30;
  }
};

__global__ void v32(int* b, const v20* v33, const int v34, const int v35) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  int v36 = blockDim.y * blockIdx.y + threadIdx.y;
  if (i < v34 && v36 < v35)
    b[i * v35 + v36] = v33->v28({v33->v26(i), v33->v27(v36)});
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");
  v1::v12("prog", a.block);
  v1::v13(a.n <= 46340, "prog", "n txt be <= 46340 (n*n txt in txt)");
  const int v34 = (int)a.n, v35 = (int)a.n;
  const size_t v37 = (size_t)v34 * v35;
  v20 v38(v34, v35, v16);

  int* v39;
  v20* v40;
  CUDA_CHECK(cudaMalloc(&v39, v37 * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&v40, sizeof(v20)));
  CUDA_CHECK(cudaMemcpy(v40, &v38, sizeof(v20), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v39, 0xff, v37 * sizeof(int)));

  const dim3 v41 = v1::v8(a.block);
  const dim3 v42((v34 + v41.x - 1) / v41.x, (v35 + v41.y - 1) / v41.y);
  const long grid = (long)v42.x * v42.y;
  auto launch = [&](cudaStream_t s) { v32<<<v42, v41, 0, s>>>(v39, v40, v34, v35); };

  auto verify = [&]() {
    std::vector<int> got(v37);
    CUDA_CHECK(cudaMemcpy(got.data(), v39, v37 * sizeof(int), cudaMemcpyDeviceToHost));
    for (size_t k = 0; k < v37; k++)
      if (got[k] < 0 || got[k] > v16) return false;
    const int v43 = v34 > 2048 ? (v34 + 2047) / 2048 : 1;
    size_t v44 = 0, v45 = 0;
    for (int i = 0; i < v34; i += v43)
      for (int v36 = 0; v36 < v35; v36++) {
        v19 v29 = {v38.v26(i), v38.v27(v36)};
        if (got[(size_t)i * v35 + v36] != v38.v28(v29)) v45++;
        v44++;
      }
    return v45 * 20 <= v44;
  };
  int v46 = bench::run("prog", a, grid, launch, verify);
  cudaFree(v39); cudaFree(v40);
  return v46;
}
