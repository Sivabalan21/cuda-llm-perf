#include <cooperative_groups.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"   // timing harness (see above)

namespace cg = cooperative_groups;

template <typename v1> struct v2
{
    typedef float v3;
};
template <> struct v2<float>
{
    typedef float3 v3;
};
template <> struct v2<double>
{
    typedef double3 v3;
};

template <typename v1> struct v4
{
    typedef float v3;
};
template <> struct v4<float>
{
    typedef float4 v3;
};
template <> struct v4<double>
{
    typedef double4 v3;
};

__constant__ float  v5;
__constant__ double v6;

template <class v1> struct v7
{
    __device__ inline operator v1 *()
    {
        extern __shared__ int __smem[];
        return (v1 *)__smem;
    }

    __device__ inline operator const v1 *() const
    {
        extern __shared__ int __smem[];
        return (v1 *)__smem;
    }
};

template <typename v1> __device__ v1 v8(v1 x) { return rsqrt(x); }

template <> __device__ float v8<float>(float x) { return rsqrtf(x); }

template <> __device__ double v8<double>(double x) { return rsqrt(x); }

#define v9(i) v10[i + blockDim.x * threadIdx.y]

#define v11(i, v12) v10[i + blockDim.x * v12]

template <typename v1> __device__ v1 v13() { return v5; }
template <> __device__ double      v13<double>() { return v6; }

template <typename v1>
__device__ typename v2<v1>::v3
v14(typename v2<v1>::v3 v15, typename v4<v1>::v3 v16, typename v4<v1>::v3 v17)
{
    typename v2<v1>::v3 r;

    r.x = v17.x - v16.x;
    r.y = v17.y - v16.y;
    r.z = v17.z - v16.z;

    v1 v18 = r.x * r.x + r.y * r.y + r.z * r.z;
    v18 += v13<v1>();

    v1 v19     = v8(v18);
    v1 v20 = v19 * v19 * v19;

    v1 s = v17.w * v20;

    v15.x += r.x * s;
    v15.y += r.y * s;
    v15.z += r.z * s;

    return v15;
}

template <typename v1>
__device__ typename v2<v1>::v3
v21(typename v4<v1>::v3 v22, typename v4<v1>::v3 *v23, int v24, cg::thread_block v25)
{
    typename v4<v1>::v3 *v10 = v7<typename v4<v1>::v3>();

    typename v2<v1>::v3 v26 = {0.0f, 0.0f, 0.0f};

    for (int v27 = 0; v27 < v24; v27++) {
        v10[threadIdx.x] = v23[v27 * blockDim.x + threadIdx.x];

        cg::sync(v25);

#pragma unroll 128

        for (unsigned int v28 = 0; v28 < blockDim.x; v28++) {
            v26 = v14<v1>(v26, v22, v10[v28]);
        }

        cg::sync(v25);
    }

    return v26;
}

template <typename v1>
__global__ void v29(typename v4<v1>::v3 *__restrict__ v30,
                                typename v4<v1>::v3 *__restrict__ v31,
                                typename v4<v1>::v3 *v32,
                                unsigned int            v33,
                                unsigned int            v34,
                                float                   v35,
                                float                   v36,
                                int                     v24)
{

    cg::thread_block v25   = cg::this_thread_block();
    int              v37 = blockIdx.x * blockDim.x + threadIdx.x;

    if (v37 >= v34) {
        return;
    }

    typename v4<v1>::v3 v38 = v31[v33 + v37];

    typename v2<v1>::v3 v39 = v21<v1>(v38, v31, v24, v25);

    typename v4<v1>::v3 v40 = v32[v33 + v37];

    v40.x += v39.x * v35;
    v40.y += v39.y * v35;
    v40.z += v39.z * v35;

    v40.x *= v36;
    v40.y *= v36;
    v40.z *= v36;

    v38.x += v40.x * v35;
    v38.y += v40.y * v35;
    v38.z += v40.z * v35;

    v30[v33 + v37] = v38;
    v32[v33 + v37]    = v40;
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");

  if (a.n % 1024 != 0 || a.n > (1L << 22)) {
    fprintf(stderr, "prog: n txt be a txt of 1024 txt <= 2^22\n");
    return 2;
  }
  const int n = (int)a.n;
  const int v41 = a.block;
  const float v35 = 0.016f, v36 = 1.0f, v42 = 0.1f;
  const float v43 = v42 * v42;
  const double v44 = (double)v43;

  std::vector<float4> v45(n), v46(n), v47(n), v48(n);
  srand(12345);
  auto v49 = []() { return 2.0f * (float)rand() / (float)RAND_MAX - 1.0f; };
  for (int i = 0; i < n; i++) {
    v45[i] = make_float4(v49(), v49(), v49(), 1.0f + 0.5f * v49());
    v46[i] = make_float4(v49(), v49(), v49(), 1.0f);
  }
  float4 *v50, *v51, *v52;
  CUDA_CHECK(cudaMalloc(&v50, n * sizeof(float4)));
  CUDA_CHECK(cudaMalloc(&v51, n * sizeof(float4)));
  CUDA_CHECK(cudaMalloc(&v52, n * sizeof(float4)));
  CUDA_CHECK(cudaMemcpy(v50, v45.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v52, v46.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v51, 0xff, n * sizeof(float4)));
  CUDA_CHECK(cudaMemcpyToSymbol(v5, &v43, sizeof(float)));
  CUDA_CHECK(cudaMemcpyToSymbol(v6, &v44, sizeof(double)));

  const long v53 = n / v41;
  const int v24 = n / v41;
  const size_t v54 = (size_t)v41 * 4 * sizeof(float);
  long v55 = 0;
  auto launch = [&](cudaStream_t s) {
    v29<float><<<v53, v41, v54, s>>>(v51, v50, v52, 0u, (unsigned int)n,
                                                         v35, v36, v24);
    v55++;
  };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(v47.data(), v51, n * sizeof(float4), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(v48.data(), v52, n * sizeof(float4), cudaMemcpyDeviceToHost));
    const double k = (double)v55;
    const double v56 = 6.0e-8;

    const int v57 = n < 512 ? n : 512;
    for (int v58 = 0; v58 < v57; v58++) {
      const int i = (int)((long)v58 * n / v57);
      const float4 v59 = v45[i];
      double v26[3] = {0, 0, 0}, v60[3] = {0, 0, 0};
      for (int v12 = 0; v12 < n; v12++) {
        const float4 v61 = v45[v12];
        double r[3] = {(double)v61.x - v59.x, (double)v61.y - v59.y, (double)v61.z - v59.z};
        double v62 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + v44;
        double v63 = 1.0 / sqrt(v62);
        double s = v61.w * v63 * v63 * v63;
        for (int v64 = 0; v64 < 3; v64++) { v26[v64] += r[v64] * s; v60[v64] += fabs(r[v64] * s); }
      }
      const double v65[3] = {v46[i].x, v46[i].y, v46[i].z};
      const double v66[3] = {v48[i].x, v48[i].y, v48[i].z};
      const double v67[3] = {v59.x, v59.y, v59.z};
      const double v68[3] = {v47[i].x, v47[i].y, v47[i].z};
      for (int v64 = 0; v64 < 3; v64++) {

        const double v69 = v65[v64] + k * v26[v64] * v35;
        const double v70 = k * v35 * (1e-3 * v60[v64] + 1e-6) +
                             2.0 * k * v56 * (fabs(v65[v64]) + k * v60[v64] * v35) + 1e-6;
        if (!(fabs(v66[v64] - v69) <= v70)) {
          fprintf(stderr, "txt %d txt[%d]: txt %.7g txt %.7g (k=%ld)\n", i, v64, v66[v64], v69, v55);
          return false;
        }

        const double v71 = v67[v64] + v66[v64] * v35;
        if (!(fabs(v68[v64] - v71) <= 4.0 * v56 * (fabs(v67[v64]) + fabs(v66[v64] * v35)) + 1e-7)) {
          fprintf(stderr, "txt %d txt[%d]: txt %.7g txt %.7g\n", i, v64, v68[v64], v71);
          return false;
        }
      }
      if (v47[i].w != v59.w || v48[i].w != v46[i].w) return false;
    }
    return true;
  };
  char v72[64];
  snprintf(v72, sizeof v72, "\"txt\": %d", v24);
  int v73 = bench::run("prog", a, v53, launch, verify, v72);
  cudaFree(v50); cudaFree(v51); cudaFree(v52);
  return v73;
}
