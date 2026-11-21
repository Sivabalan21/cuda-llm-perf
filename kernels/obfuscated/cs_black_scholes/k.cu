#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"   // timing harness (see above)

__device__ inline float v1(float d)
{
    const float v2       = 0.31938153f;
    const float v3       = -0.356563782f;
    const float v4       = 1.781477937f;
    const float v5       = -1.821255978f;
    const float v6       = 1.330274429f;
    const float v7 = 0.39894228040143267793994605993438f;

    float v8 = __fdividef(1.0f, (1.0f + 0.2316419f * fabsf(d)));

    float v9 = v7 * __expf(-0.5f * d * d) * (v8 * (v2 + v8 * (v3 + v8 * (v4 + v8 * (v5 + v8 * v6)))));

    if (d > 0)
        v9 = 1.0f - v9;

    return v9;
}

__device__ inline void v10(float &v11,
                                           float &v12,
                                           float  v13,
                                           float  v14,
                                           float  v15,
                                           float  v16,
                                           float  v17
)
{
    float v18, v19;
    float v20, v21, v22, v23;

    v18 = __fdividef(1.0F, rsqrtf(v15));
    v20    = __fdividef(__logf(v13 / v14) + (v16 + 0.5f * v17 * v17) * v15, v17 * v18);
    v21    = v20 - v17 * v18;

    v22 = v1(v20);
    v23 = v1(v21);

    v19      = __expf(-v16 * v15);
    v11 = v13 * v22 - v14 * v19 * v23;
    v12  = v14 * v19 * (1.0f - v23) - v13 * (1.0f - v22);
}

__global__ void v24(float2 *__restrict v25,
                                                       float2 *__restrict v26,
                                                       float2 *__restrict v27,
                                                       float2 *__restrict v28,
                                                       float2 *__restrict v29,
                                                       float v30,
                                                       float v31,
                                                       int   v32)
{

    const int opt = blockDim.x * blockIdx.x + threadIdx.x;

    if (opt < (v32 / 2)) {
        float v33, v34;
        float v35, v36;
        v10(v33,
                            v35,
                            v27[opt].x,
                            v28[opt].x,
                            v29[opt].x,
                            v30,
                            v31);
        v10(v34,
                            v36,
                            v27[opt].y,
                            v28[opt].y,
                            v29[opt].y,
                            v30,
                            v31);
        v25[opt] = make_float2(v33, v34);
        v26[opt]  = make_float2(v35, v36);
    }
}

static double v37(double d) {
  const double v2 = 0.31938153, v3 = -0.356563782, v4 = 1.781477937, v5 = -1.821255978, v6 = 1.330274429;
  const double v7 = 0.39894228040143267793994605993438;
  double v8 = 1.0 / (1.0 + 0.2316419 * fabs(d));
  double v9 = v7 * exp(-0.5 * d * d) * (v8 * (v2 + v8 * (v3 + v8 * (v4 + v8 * (v5 + v8 * v6)))));
  if (d > 0) v9 = 1.0 - v9;
  return v9;
}
static void v38(double& v39, double& v40, double v13, double v14, double v15, double v16, double v17) {
  double v18 = sqrt(v15);
  double v20 = (log(v13 / v14) + (v16 + 0.5 * v17 * v17) * v15) / (v17 * v18);
  double v21 = v20 - v17 * v18;
  double v22 = v37(v20), v23 = v37(v21);
  double v19 = exp(-v16 * v15);
  v39 = v13 * v22 - v14 * v19 * v23;
  v40 = v14 * v19 * (1.0 - v23) - v13 * (1.0 - v22);
}

static float v41(float v42, float v43) {
  float t = (float)rand() / (float)RAND_MAX;
  return (1.0f - t) * v42 + t * v43;
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");
  if (a.n % 2 != 0 || a.n > (1L << 30)) { fprintf(stderr, "prog: n txt be txt txt <= 2^30\n"); return 2; }
  const int v32 = (int)a.n;
  const float v44 = 0.02f, v45 = 0.30f;
  std::vector<float> v46(v32), v47(v32), v48(v32), v49(v32), v50(v32);
  srand(5347);
  for (int i = 0; i < v32; i++) {
    v46[i] = v41(5.0f, 30.0f);
    v47[i] = v41(1.0f, 100.0f);
    v48[i] = v41(0.25f, 10.0f);
  }
  const size_t bytes = (size_t)v32 * sizeof(float);
  float *v51, *v52, *v53, *v54, *v55;
  CUDA_CHECK(cudaMalloc(&v51, bytes));
  CUDA_CHECK(cudaMalloc(&v52, bytes));
  CUDA_CHECK(cudaMalloc(&v53, bytes));
  CUDA_CHECK(cudaMalloc(&v54, bytes));
  CUDA_CHECK(cudaMalloc(&v55, bytes));
  CUDA_CHECK(cudaMemcpy(v53, v46.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v54, v47.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v55, v48.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v51, 0xff, bytes));
  CUDA_CHECK(cudaMemset(v52, 0xff, bytes));

  const int v56 = a.block;
  const long v57 = ((long)(v32 / 2) + v56 - 1) / v56;
  auto launch = [&](cudaStream_t s) {
    v24<<<v57, v56, 0, s>>>((float2*)v51, (float2*)v52, (float2*)v53, (float2*)v54,
                                                (float2*)v55, v44, v45, v32);
  };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(v49.data(), v51, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(v50.data(), v52, bytes, cudaMemcpyDeviceToHost));

    double v58 = 0, v59 = 0, v60 = 0, v61 = 0, v62 = 0;
    for (int i = 0; i < v32; i++) {
      double v39, v40;
      v38(v39, v40, v46[i], v47[i], v48[i], v44, v45);
      if (!std::isfinite(v49[i]) || !std::isfinite(v50[i])) return false;
      double v63 = fabs(v49[i] - v39), v64 = fabs(v50[i] - v40);
      v58 += v63; v59 += fabs(v39); v60 += v64; v61 += fabs(v40);
      if (v63 > v62) v62 = v63;
      if (v64 > v62) v62 = v64;
    }
    double v65 = v58 / v59, v66 = v60 / v61;
    if (!(v65 < 1e-6 && v66 < 1e-5 && v62 < 1e-2)) {
      fprintf(stderr, "L1 txt %.3e  L1 txt %.3e  txt txt %.3e\n", v65, v66, v62);
      return false;
    }
    return true;
  };
  int v67 = bench::run("prog", a, v57, launch, verify);
  cudaFree(v51); cudaFree(v52); cudaFree(v53); cudaFree(v54); cudaFree(v55);
  return v67;
}
