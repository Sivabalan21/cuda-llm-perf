#include <cooperative_groups.h>
#include <cstdio>
#include <vector>

#include "bench_util.cuh"   // timing harness (see above)

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <vector>

namespace v1 {

inline std::vector<int> make_input(size_t n) {
  std::vector<int> x(n);
  srand(12345);
  for (size_t i = 0; i < n; i++) x[i] = rand() & 0xFF;
  return x;
}

inline bool v2(unsigned int x) { return ((x & (x - 1)) == 0); }

inline void v3(int block, std::initializer_list<int> v4, const char* name) {
  for (int v : v4)
    if (v == block) return;
  fprintf(stderr, "%s: --txt %d txt txt (txt:", name, block);
  for (int v : v4) fprintf(stderr, " %d", v);
  fprintf(stderr, ")\n");
  std::exit(2);
}

inline std::vector<long long> v5(const std::vector<int>& x, size_t n, size_t v6,
                                           size_t v7, long v8) {
  std::vector<long long> v9(v8, 0);
  for (long b = 0; b < v8; b++) {
    long long s = 0;
    for (size_t v10 = (size_t)b * v6; v10 < n; v10 += v7) {
      size_t end = v10 + v6 < n ? v10 + v6 : n;
      for (size_t i = v10; i < end; i++) s += x[i];
      if (v7 == 0) break;
    }
    v9[b] = s;
  }
  return v9;
}

inline bool v11(const std::vector<int>& got, const std::vector<long long>& want) {
  if (got.size() != want.size()) return false;
  for (size_t i = 0; i < got.size(); i++)
    if ((long long)got[i] != want[i]) {
      fprintf(stderr, "txt %zu: txt %d txt %lld\n", i, got[i], want[i]);
      return false;
    }
  return true;
}

}

namespace cg = cooperative_groups;

template <class v12> struct v13
{
    __device__ inline operator v12 *()
    {
        extern __shared__ int __smem[];
        return (v12 *)__smem;
    }

    __device__ inline operator const v12 *() const
    {
        extern __shared__ int __smem[];
        return (v12 *)__smem;
    }
};

template <> struct v13<double>
{
    __device__ inline operator double *()
    {
        extern __shared__ double __smem_d[];
        return (double *)__smem_d;
    }

    __device__ inline operator const double *() const
    {
        extern __shared__ double __smem_d[];
        return (double *)__smem_d;
    }
};

template <class v12> __global__ void v14(v12 *v15, v12 *v16, unsigned int n)
{

    cg::thread_block v17   = cg::this_thread_block();
    v12               *v18 = v13<v12>();

    unsigned int v19 = threadIdx.x;
    unsigned int i   = blockIdx.x * (blockDim.x * 2) + threadIdx.x;

    v12 v20 = (i < n) ? v15[i] : 0;

    if (i + blockDim.x < n)
        v20 += v15[i + blockDim.x];

    v18[v19] = v20;
    cg::sync(v17);

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (v19 < s) {
            v18[v19] = v20 = v20 + v18[v19 + s];
        }

        cg::sync(v17);
    }

    if (v19 == 0)
        v16[blockIdx.x] = v20;
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");
  v1::v3(a.block, {64, 128, 256, 512, 1024}, "prog");
  if (a.n > (1L << 30)) { fprintf(stderr, "prog: n txt be <= 2^30\n"); return 2; }
  const unsigned int n = (unsigned int)a.n;
  const std::vector<int> h = v1::make_input(n);

  const int v21 = a.block;

  const long v22 = (long)2 * v21;
  const long v8 = ((long)n + v22 - 1) / v22;

  const size_t v23 = v21 * sizeof(int);

  int *v24, *v25;
  CUDA_CHECK(cudaMalloc(&v24, sizeof(int) * (size_t)n));
  CUDA_CHECK(cudaMalloc(&v25, sizeof(int) * (size_t)v8));
  CUDA_CHECK(cudaMemcpy(v24, h.data(), sizeof(int) * (size_t)n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v25, 0xff, sizeof(int) * (size_t)v8));

  auto launch = [&](cudaStream_t s) { v14<int><<<v8, v21, v23, s>>>(v24, v25, n); };
  auto verify = [&]() {
    std::vector<int> got(v8);
    CUDA_CHECK(cudaMemcpy(got.data(), v25, sizeof(int) * (size_t)v8, cudaMemcpyDeviceToHost));

    return v1::v11(got, v1::v5(h, n, v22, n, v8));
  };
  int v26 = bench::run("prog", a, v8, launch, verify);
  cudaFree(v24); cudaFree(v25);
  return v26;
}
