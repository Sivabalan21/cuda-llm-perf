#include <algorithm>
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

__global__ void v16( const int v17,
    const int v18,
    const float *__restrict__ x,
    const float *__restrict__ y,
    const float *__restrict__ v19,
    float *__restrict__ v20,
    const float v21 )
{
  const int v22  = ( blockIdx.x * blockDim.x + threadIdx.x ) ;
  const int v23 = ( blockDim.x * gridDim.x ) ;

  for ( int v24 = v22; v24 < v18; v24 += v23 ) {

    float v25 = v19[v24] ;

    float v26 = 0;
    float v27 = 0;
    float v28 = 0;
    float ss = 0;
    float v29 = 0;
    float v30;
    float s;

    for ( int v31 = 0; v31 < v17; v31++ ) {
      sincosf( v25 * x[v31], &s, &v30 );
      v26 += y[v31] * v30;
      v27 += y[v31] * s;
      v28 += v30 * v30;
      ss += s * s;
      v29 += v30 * s;
    }

    float v32;
    float v33;
    float v34 = atan2f( 2.0f * v29, v28 - ss ) / ( 2.0f * v25 ) ;
    sincosf( v25 * v34, &v33, &v32 );
    float v35 = v32 * v32 ;
    float v36 = v33 * v33 ;
    float v37 = 2.0f * v32 * v33 ;

    v20[v24] = ( 0.5f * ( ( ( v32 * v26 + v33 * v27 ) * ( v32 * v26 + v33 * v27 ) /
            ( v35 * v28 + v37 * v29 + v36 * ss ) ) +
          ( ( v32 * v27 - v33 * v26 ) * ( v32 * v27 - v33 * v26 ) /
            ( v35 * ss - v37 * v29 + v36 * v28 ) ) ) ) * v21;
  }
}

static double v38(int v17, const float* x, const float* y, float v25, float v21) {
  double v26 = 0, v27 = 0, v28 = 0, ss = 0, v29 = 0;
  for (int v31 = 0; v31 < v17; v31++) {
    float v39 = v25 * x[v31];
    double v30 = std::cos((double)v39), s = std::sin((double)v39);
    v26 += y[v31] * v30; v27 += y[v31] * s; v28 += v30 * v30; ss += s * s; v29 += v30 * s;
  }
  double v34 = std::atan2(2.0 * v29, v28 - ss) / (2.0 * v25);
  double v32 = std::cos(v25 * v34), v33 = std::sin(v25 * v34);
  double v35 = v32 * v32, v36 = v33 * v33, v37 = 2.0 * v32 * v33;
  double v40 = (v32 * v26 + v33 * v27);
  double v41 = (v32 * v27 - v33 * v26);
  return 0.5 * (v40 * v40 / (v35 * v28 + v37 * v29 + v36 * ss) +
                v41 * v41 / (v35 * ss - v37 * v29 + v36 * v28)) * v21;
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");
  v1::v12("prog", a.block);
  v1::v13(a.n < (1L << 31), "prog", "n txt txt in txt");
  const int v17 = 1000;
  const int v18 = (int)a.n;

  const float v42 = 2.f;
  const float w = 1.0f;
  const float v43 = 1.57f;
  std::vector<float> x(v17), y(v17), f(v18), v44(v18);
  for (int i = 0; i < v17; i++) x[i] = 0.01f + i*(31.4f - 0.01f)/v17;
  for (int i = 0; i < v17; i++) y[i] = v42 * sinf(w*x[i]+v43);
  for (int i = 0; i < v18; i++) f[i] = 0.01f + i*(10.f-0.01f)/v18;
  const float v21 = 2.0f/1.5f;

  float *v45, *v46, *v47, *v48;
  CUDA_CHECK(cudaMalloc(&v45, sizeof(float) * v17));
  CUDA_CHECK(cudaMalloc(&v46, sizeof(float) * v17));
  CUDA_CHECK(cudaMalloc(&v47, sizeof(float) * (size_t)v18));
  CUDA_CHECK(cudaMalloc(&v48, sizeof(float) * (size_t)v18));
  CUDA_CHECK(cudaMemcpy(v45, x.data(), sizeof(float) * v17, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v46, y.data(), sizeof(float) * v17, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v47, f.data(), sizeof(float) * (size_t)v18, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v48, 0xff, sizeof(float) * (size_t)v18));

  const long grid = ((long)v18 + a.block - 1) / a.block;
  auto launch = [&](cudaStream_t s) {
    v16<<<grid, a.block, 0, s>>>(v17, v18, v45, v46, v47, v48, v21);
  };

  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(v44.data(), v48, sizeof(float) * (size_t)v18, cudaMemcpyDeviceToHost));
    const int v49 = v18 > 65536 ? (v18 + 65535) / 65536 : 1;
    std::vector<double> want;
    double v50 = 0;
    for (int i = 0; i < v18; i += v49) {
      want.push_back(v38(v17, x.data(), y.data(), f[i], v21));
      v50 = std::max(v50, std::fabs(want.back()));
    }
    size_t k = 0;
    for (int i = 0; i < v18; i += v49, k++)
      if (!bench::close_rel(v44[i], want[k], 2e-3, 1e-3 * v50)) return false;
    return true;
  };
  char v51[64];
  snprintf(v51, sizeof v51, "\"txt\": %d", v17);
  int v52 = bench::run("prog", a, grid, launch, verify, v51);
  cudaFree(v45); cudaFree(v46); cudaFree(v47); cudaFree(v48);
  return v52;
}
