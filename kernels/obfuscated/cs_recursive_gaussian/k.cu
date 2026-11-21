#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"   // timing harness (see above)

#include <cuda_runtime.h>

inline __host__ __device__ float4 make_float4(float s) { return make_float4(s, s, s, s); }
inline __host__ __device__ float4 operator+(float4 a, float4 b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
inline __host__ __device__ float4 operator-(float4 a, float4 b) {
  return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}
inline __host__ __device__ float4 operator*(float b, float4 a) {
  return make_float4(b * a.x, b * a.y, b * a.z, b * a.w);
}
inline __host__ __device__ float4 operator*(float4 a, float b) {
  return make_float4(a.x * b, a.y * b, a.z * b, a.w * b);
}

typedef unsigned int uint;

#define v1 1

__device__ uint v2(float4 v3)
{
    v3.x = __saturatef(v3.x);
    v3.y = __saturatef(v3.y);
    v3.z = __saturatef(v3.z);
    v3.w = __saturatef(v3.w);
    return (uint(v3.w * 255) << 24) | (uint(v3.z * 255) << 16) | (uint(v3.y * 255) << 8) | uint(v3.x * 255);
}

__device__ float4 v4(uint v5)
{
    float4 v3;
    v3.x = (v5 & 0xff) / 255.0f;
    v3.y = ((v5 >> 8) & 0xff) / 255.0f;
    v3.z = ((v5 >> 16) & 0xff) / 255.0f;
    v3.w = ((v5 >> 24) & 0xff) / 255.0f;
    return v3;
}

__global__ void v6(uint *v7,
                                         uint *v8,
                                         int   w,
                                         int   h,
                                         float v9,
                                         float v10,
                                         float v11,
                                         float v12,
                                         float v13,
                                         float v14,
                                         float v15,
                                         float v16)
{
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;

    if (x >= w)
        return;

    v7 += x;
    v8 += x;

    float4 v17 = make_float4(0.0f);
    float4 v18 = make_float4(0.0f);
    float4 v19 = make_float4(0.0f);
#if v1
    v17 = v4(*v7);
    v19 = v15 * v17;
    v18 = v19;
#endif

    for (int y = 0; y < h; y++) {
        float4 v20 = v4(*v7);
        float4 v21 = v9 * v20 + v10 * v17 - v13 * v18 - v14 * v19;
        *v8       = v2(v21);
        v7 += w;
        v8 += w;
        v17 = v20;
        v19 = v18;
        v18 = v21;
    }

    v7 -= w;
    v8 -= w;

    float4 v22 = make_float4(0.0f);
    float4 v23 = make_float4(0.0f);
    float4 v24 = make_float4(0.0f);
    float4 v25 = make_float4(0.0f);
#if v1
    v22 = v23 = v4(*v7);
    v24      = v16 * v22;
    v25      = v24;
#endif

    for (int y = h - 1; y >= 0; y--) {
        float4 v20 = v4(*v7);
        float4 v21 = v11 * v22 + v12 * v23 - v13 * v24 - v14 * v25;
        v23        = v22;
        v22        = v20;
        v25        = v24;
        v24        = v21;
        *v8       = v2(v4(*v8) + v21);
        v7 -= w;
        v8 -= w;
    }
}

static float v26(float x) { return x > 0.0f ? (x < 1.0f ? x : 1.0f) : 0.0f; }
static uint v27(float4 v3) {
  v3.x = v26(v3.x); v3.y = v26(v3.y); v3.z = v26(v3.z); v3.w = v26(v3.w);
  return (uint(v3.w * 255) << 24) | (uint(v3.z * 255) << 16) | (uint(v3.y * 255) << 8) | uint(v3.x * 255);
}
static float4 v28(uint v5) {
  float4 v3;
  v3.x = (v5 & 0xff) / 255.0f;
  v3.y = ((v5 >> 8) & 0xff) / 255.0f;
  v3.z = ((v5 >> 16) & 0xff) / 255.0f;
  v3.w = ((v5 >> 24) & 0xff) / 255.0f;
  return v3;
}

static void v29(const uint* v7, uint* v8, int w, int h, float v9, float v10, float v11, float v12, float v13,
                        float v14, float v15, float v16) {
  std::vector<float4> v17(w), v18(w), v19(w);
  for (int x = 0; x < w; x++) {
    v17[x] = v28(v7[x]);
    v19[x] = v15 * v17[x];
    v18[x] = v19[x];
  }
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      float4 v20 = v28(v7[(size_t)y * w + x]);
      float4 v21 = v9 * v20 + v10 * v17[x] - v13 * v18[x] - v14 * v19[x];
      v8[(size_t)y * w + x] = v27(v21);
      v17[x] = v20; v19[x] = v18[x]; v18[x] = v21;
    }
  std::vector<float4>& v22 = v17; std::vector<float4>& v24 = v18;
  std::vector<float4> v23(w), v25(w);
  for (int x = 0; x < w; x++) {
    v22[x] = v23[x] = v28(v7[(size_t)(h - 1) * w + x]);
    v24[x] = v16 * v22[x];
    v25[x] = v24[x];
  }
  for (int y = h - 1; y >= 0; y--)
    for (int x = 0; x < w; x++) {
      float4 v20 = v28(v7[(size_t)y * w + x]);
      float4 v21 = v11 * v22[x] + v12 * v23[x] - v13 * v24[x] - v14 * v25[x];
      v23[x] = v22[x]; v22[x] = v20; v25[x] = v24[x]; v24[x] = v21;
      v8[(size_t)y * w + x] = v27(v28(v8[(size_t)y * w + x]) + v21);
    }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");
  if (a.n < 2 || a.n > 32768) { fprintf(stderr, "prog: n txt be in [2, 32768]\n"); return 2; }
  const int v30 = (int)a.n, v31 = (int)a.n;
  const size_t v32 = (size_t)v30 * v31;

  const float v33 = 10.0f;
  const float v34 = v33 < 0.1f ? 0.1f : v33, v35 = 1.695f / v34, v36 = (float)std::exp(-v35),
              v37 = (float)std::exp(-2 * v35), v13 = -2 * v36, v14 = v37;
  const float k = (1 - v36) * (1 - v36) / (1 + 2 * v35 * v36 - v37);
  const float v9 = k, v10 = k * (v35 - 1) * v36, v11 = k * (v35 + 1) * v36, v12 = -k * v37;
  const float v15 = (v9 + v10) / (1 + v13 + v14), v16 = (v11 + v12) / (1 + v13 + v14);

  std::vector<uint> v38(v32), v39(v32), v40(v32);
  srand(12345);
  for (size_t i = 0; i < v32; i++)
    v38[i] = ((uint)rand() & 0xffffu) | (((uint)rand() & 0xffffu) << 16);
  uint *v41, *v42;
  CUDA_CHECK(cudaMalloc(&v41, v32 * sizeof(uint)));
  CUDA_CHECK(cudaMalloc(&v42, v32 * sizeof(uint)));
  CUDA_CHECK(cudaMemcpy(v41, v38.data(), v32 * sizeof(uint), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v42, 0, v32 * sizeof(uint)));

  const int v43 = a.block;
  const long v44 = (v30 + v43 - 1) / v43;
  auto launch = [&](cudaStream_t s) {
    v6<<<v44, v43, 0, s>>>(v41, v42, v30, v31, v9, v10, v11, v12, v13, v14,
                                                         v15, v16);
  };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(v39.data(), v42, v32 * sizeof(uint), cudaMemcpyDeviceToHost));

    v29(v38.data(), v40.data(), v30, v31, v9, v10, v11, v12, v13, v14, v15, v16);
    for (size_t i = 0; i < v32; i++)
      for (int v5 = 0; v5 < 32; v5 += 8) {
        int v45 = (v39[i] >> v5) & 0xff, r = (v40[i] >> v5) & 0xff;
        if (abs(v45 - r) > 2) {
          fprintf(stderr, "txt %zu txt %d: txt %d txt %d\n", i, v5 / 8, v45, r);
          return false;
        }
      }
    return true;
  };
  int v46 = bench::run("prog", a, v44, launch, verify);
  cudaFree(v41); cudaFree(v42);
  return v46;
}
