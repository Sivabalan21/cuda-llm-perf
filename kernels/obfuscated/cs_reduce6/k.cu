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

template <class v12, unsigned int v14, bool v15> __global__ void v16(v12 *v17, v12 *v18, unsigned int n)
{

    cg::thread_block v19   = cg::this_thread_block();
    v12               *v20 = v13<v12>();

    unsigned int v21      = threadIdx.x;
    unsigned int v22 = v14 * gridDim.x;

    v12 v23 = 0;

    if (v15) {
        unsigned int i = blockIdx.x * v14 * 2 + threadIdx.x;
        v22       = v22 << 1;

        while (i < n) {
            v23 += v17[i];

            if ((i + v14) < n) {
                v23 += v17[i + v14];
            }
            i += v22;
        }
    }
    else {
        unsigned int i = blockIdx.x * v14 + threadIdx.x;
        while (i < n) {
            v23 += v17[i];
            i += v22;
        }
    }

    v20[v21] = v23;
    cg::sync(v19);

    if ((v14 >= 512) && (v21 < 256)) {
        v20[v21] = v23 = v23 + v20[v21 + 256];
    }

    cg::sync(v19);

    if ((v14 >= 256) && (v21 < 128)) {
        v20[v21] = v23 = v23 + v20[v21 + 128];
    }

    cg::sync(v19);

    if ((v14 >= 128) && (v21 < 64)) {
        v20[v21] = v23 = v23 + v20[v21 + 64];
    }

    cg::sync(v19);

    cg::thread_block_tile<32> v24 = cg::tiled_partition<32>(v19);

    if (v19.thread_rank() < 32) {

        if (v14 >= 64)
            v23 += v20[v21 + 32];

        for (int v25 = v24.size() / 2; v25 > 0; v25 /= 2) {
            v23 += v24.shfl_down(v23, v25);
        }
    }

    if (v19.thread_rank() == 0)
        v18[blockIdx.x] = v23;
}

template <unsigned int v14>
static void v26(bool v27, long v8, size_t v28, cudaStream_t s, int* v29, int* v30,
                           unsigned int n) {
  if (v27)
    v16<int, v14, true><<<v8, v14, v28, s>>>(v29, v30, n);
  else
    v16<int, v14, false><<<v8, v14, v28, s>>>(v29, v30, n);
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");
  v1::v3(a.block, {64, 128, 256, 512}, "prog");
  if (a.n > (1L << 30)) { fprintf(stderr, "prog: n txt be <= 2^30\n"); return 2; }
  const unsigned int n = (unsigned int)a.n;
  const std::vector<int> h = v1::make_input(n);

  const int v31 = a.block;
  const bool v27 = v1::v2(n);
  int dev = 0, v32 = 0, v33 = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&v32, cudaDevAttrMultiProcessorCount, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&v33, cudaDevAttrMaxThreadsPerMultiProcessor, dev));
  const long v34 = (long)v32 * (v33 / v31);

  long v8 = ((long)n + 2L * v31 - 1) / (2L * v31);
  if (v8 > v34) v8 = v34;

  const size_t v6 = v27 ? 2 * (size_t)v31 : (size_t)v31;
  const size_t v7 = v6 * (size_t)v8;
  if ((double)((n + v7 - 1) / v7) * v6 * 255.0 > 2.0e9) {
    fprintf(stderr, "prog: n txt txt txt txt txt txt at txt txt\n");
    return 2;
  }
  const size_t v28 = v31 * sizeof(int);

  int *v29, *v30;
  CUDA_CHECK(cudaMalloc(&v29, sizeof(int) * (size_t)n));
  CUDA_CHECK(cudaMalloc(&v30, sizeof(int) * (size_t)v8));
  CUDA_CHECK(cudaMemcpy(v29, h.data(), sizeof(int) * (size_t)n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v30, 0xff, sizeof(int) * (size_t)v8));

  auto launch = [&](cudaStream_t s) {
    switch (v31) {
      case 512: v26<512>(v27, v8, v28, s, v29, v30, n); break;
      case 256: v26<256>(v27, v8, v28, s, v29, v30, n); break;
      case 128: v26<128>(v27, v8, v28, s, v29, v30, n); break;
      case 64:  v26<64>(v27, v8, v28, s, v29, v30, n); break;
    }
  };
  auto verify = [&]() {
    std::vector<int> got(v8);
    CUDA_CHECK(cudaMemcpy(got.data(), v30, sizeof(int) * (size_t)v8, cudaMemcpyDeviceToHost));

    return v1::v11(got, v1::v5(h, n, v6, v7, v8));
  };
  char v35[96];
  snprintf(v35, sizeof v35, "\"txt\": %s, \"txt\": %ld", v27 ? "txt" : "txt", v34);
  int v36 = bench::run("prog", a, v8, launch, verify, v35);
  cudaFree(v29); cudaFree(v30);
  return v36;
}
