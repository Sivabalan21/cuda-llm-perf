#include <cmath>
#include <vector>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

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

#define v16 768

__global__ void v17(float* __restrict__ out, float* __restrict__ mean, float* __restrict__ v18,
                                    const float*  __restrict__ v19, const float*  __restrict__ v20,
                                    const float* __restrict__ v21, int v22, int v23) {
    namespace cg = cooperative_groups;
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> v24 = cg::tiled_partition<32>(block);

    int v25 = blockIdx.x * v24.meta_group_size() + v24.meta_group_rank();
    if(v25 >= v22) {
        return;
    }

    const float* x = v19 + v25 * v23;

    float sum = 0.0f;
    for (int i = v24.thread_rank(); i < v23; i += v24.size()) {
        sum += x[i];
    }
    sum = cg::reduce(v24, sum, cg::plus<float>{});
    float m = sum / v23;
    if(v24.thread_rank() == 0 && mean != nullptr) {
        __stcs(mean + v25, m);
    }

    sum = 0.0f;
    for (int i = v24.thread_rank(); i < v23; i += v24.size()) {
        float v26 = x[i] - m;
        sum += v26 * v26;
    }
    sum = cg::reduce(v24, sum, cg::plus<float>{});
    float s = rsqrtf(sum / v23 + 1e-5f);
    if(v24.thread_rank() == 0 && v18 != nullptr) {
        __stcs(v18 + v25, s);
    }

    float* o = out + v25 * v23;
    for (int v27 = v24.thread_rank(); v27 < v23; v27 += v24.size()) {

        float n = s * (__ldcs(x+v27) - m);
        __stcs(o+v27, n * v20[v27] + v21[v27]);
    }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");
  v1::v12("prog", a.block);
  v1::v13(a.n * (long)v16 < (1L << 31), "prog", "n * 768 txt txt in txt");
  const int v22 = (int)a.n, v23 = v16;
  const size_t v28 = (size_t)v22 * v23;

  std::vector<float> v19(v28), v20(v23), v21(v23), out(v28), mean(v22), v18(v22);
  v1::v2 v29(0);
  for (size_t i = 0; i < v28; i++) v19[i] = v29.v5(-1.f, 1.f);
  for (int i = 0; i < v23; i++) v20[i] = v29.v5(-1.f, 1.f);
  for (int i = 0; i < v23; i++) v21[i] = v29.v5(-1.f, 1.f);

  float *v30, *v31, *v32, *v33, *v34, *v35;
  CUDA_CHECK(cudaMalloc(&v30, v28 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&v31, v22 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&v32, v22 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&v33, v28 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&v34, v23 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&v35, v23 * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(v33, v19.data(), v28 * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v34, v20.data(), v23 * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v35, v21.data(), v23 * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v30, 0xff, v28 * sizeof(float)));
  CUDA_CHECK(cudaMemset(v31, 0xff, v22 * sizeof(float)));
  CUDA_CHECK(cudaMemset(v32, 0xff, v22 * sizeof(float)));

  const long grid = ((long)v22 * 32 + a.block - 1) / a.block;
  auto launch = [&](cudaStream_t s) {
    v17<<<grid, a.block, 0, s>>>(v30, v31, v32, v33, v34, v35, v22, v23);
  };

  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(out.data(), v30, v28 * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(mean.data(), v31, v22 * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(v18.data(), v32, v22 * sizeof(float), cudaMemcpyDeviceToHost));
    for (int r = 0; r < v22; r++) {
      const float* x = &v19[(size_t)r * v23];
      double m = 0, v = 0;
      for (int v27 = 0; v27 < v23; v27++) m += x[v27];
      m /= v23;
      for (int v27 = 0; v27 < v23; v27++) v += (x[v27] - m) * (x[v27] - m);
      double s = 1.0 / std::sqrt(v / v23 + 1e-5);
      if (!bench::close_rel(mean[r], m, 1e-4, 1e-5)) return false;
      if (!bench::close_rel(v18[r], s, 1e-4, 1e-5)) return false;
      for (int v27 = 0; v27 < v23; v27++) {
        double want = s * (x[v27] - m) * v20[v27] + v21[v27];
        if (!bench::close_rel(out[(size_t)r * v23 + v27], want, 1e-4, 1e-4)) return false;
      }
    }
    return true;
  };
  char v36[64];
  snprintf(v36, sizeof v36, "\"txt\": %d", v23);
  int v37 = bench::run("prog", a, grid, launch, verify, v36);
  cudaFree(v30); cudaFree(v31); cudaFree(v32); cudaFree(v33); cudaFree(v34); cudaFree(v35);
  return v37;
}
