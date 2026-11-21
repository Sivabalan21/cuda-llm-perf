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
    unsigned int i   = blockIdx.x * blockDim.x + threadIdx.x;

    v18[v19] = (i < n) ? v15[i] : 0;

    cg::sync(v17);

    for (unsigned int s = 1; s < blockDim.x; s *= 2) {

        if ((v19 % (2 * s)) == 0) {
            v18[v19] += v18[v19 + s];
        }

        cg::sync(v17);
    }

    if (v19 == 0)
        v16[blockIdx.x] = v18[0];
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");
  v1::v3(a.block, {64, 128, 256, 512, 1024}, "prog");
  if (a.n > (1L << 30)) { fprintf(stderr, "prog: n txt be <= 2^30\n"); return 2; }
  const unsigned int n = (unsigned int)a.n;
  const std::vector<int> h = v1::make_input(n);

  const int v20 = a.block;

  const long v21 = (long)1 * v20;
  const long v8 = ((long)n + v21 - 1) / v21;

  const size_t v22 = v20 * sizeof(int);

  int *v23, *v24;
  CUDA_CHECK(cudaMalloc(&v23, sizeof(int) * (size_t)n));
  CUDA_CHECK(cudaMalloc(&v24, sizeof(int) * (size_t)v8));
  CUDA_CHECK(cudaMemcpy(v23, h.data(), sizeof(int) * (size_t)n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v24, 0xff, sizeof(int) * (size_t)v8));

  auto launch = [&](cudaStream_t s) { v14<int><<<v8, v20, v22, s>>>(v23, v24, n); };
  auto verify = [&]() {
    std::vector<int> got(v8);
    CUDA_CHECK(cudaMemcpy(got.data(), v24, sizeof(int) * (size_t)v8, cudaMemcpyDeviceToHost));

    return v1::v11(got, v1::v5(h, n, v21, n, v8));
  };
  int v25 = bench::run("prog", a, v8, launch, verify);
  cudaFree(v23); cudaFree(v24);
  return v25;
}
