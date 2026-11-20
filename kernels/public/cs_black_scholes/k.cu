// Black-Scholes call and put prices for n European options (fp32, fast intrinsics:
// __expf, __logf, __fdividef, rsqrtf; polynomial CND). Two options per thread (float2).
// Origin: NVIDIA/cuda-samples cpp/5_Domain_Specific/BlackScholes/BlackScholes_kernel.cuh @ 0ec046d5e99d7214cc8e9fbac2cc1e66f3019878, kernel BlackScholesGPU (BSD-3-Clause)
// Kernel code copied unchanged EXCEPT: "__launch_bounds__(128)" removed from BlackScholesGPU,
// because it makes launches with more than 128 threads per block fail. Host code is new;
// inputs, Riskfree = 0.02 and Volatility = 0.30 as in upstream BlackScholes.cu.
// Build: nvcc -O3 -arch=sm_75 -Xptxas -v -I harness kernels/public/cs_black_scholes/k.cu -o build/kernels/cs_black_scholes
// Run:   build/kernels/cs_black_scholes --n N --block B   (N = number of options, even)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"

// ---- begin upstream code (BlackScholes_kernel.cuh lines 28-119; one edit, see header) ----
////////////////////////////////////////////////////////////////////////////////
// Polynomial approximation of cumulative normal distribution function
////////////////////////////////////////////////////////////////////////////////
__device__ inline float cndGPU(float d)
{
    const float A1       = 0.31938153f;
    const float A2       = -0.356563782f;
    const float A3       = 1.781477937f;
    const float A4       = -1.821255978f;
    const float A5       = 1.330274429f;
    const float RSQRT2PI = 0.39894228040143267793994605993438f;

    float K = __fdividef(1.0f, (1.0f + 0.2316419f * fabsf(d)));

    float cnd = RSQRT2PI * __expf(-0.5f * d * d) * (K * (A1 + K * (A2 + K * (A3 + K * (A4 + K * A5)))));

    if (d > 0)
        cnd = 1.0f - cnd;

    return cnd;
}

////////////////////////////////////////////////////////////////////////////////
// Black-Scholes formula for both call and put
////////////////////////////////////////////////////////////////////////////////
__device__ inline void BlackScholesBodyGPU(float &CallResult,
                                           float &PutResult,
                                           float  S, // Stock price
                                           float  X, // Option strike
                                           float  T, // Option years
                                           float  R, // Riskless rate
                                           float  V  // Volatility rate
)
{
    float sqrtT, expRT;
    float d1, d2, CNDD1, CNDD2;

    sqrtT = __fdividef(1.0F, rsqrtf(T));
    d1    = __fdividef(__logf(S / X) + (R + 0.5f * V * V) * T, V * sqrtT);
    d2    = d1 - V * sqrtT;

    CNDD1 = cndGPU(d1);
    CNDD2 = cndGPU(d2);

    // Calculate Call and Put simultaneously
    expRT      = __expf(-R * T);
    CallResult = S * CNDD1 - X * expRT * CNDD2;
    PutResult  = X * expRT * (1.0f - CNDD2) - S * (1.0f - CNDD1);
}

////////////////////////////////////////////////////////////////////////////////
// Process an array of optN options on GPU
////////////////////////////////////////////////////////////////////////////////
__global__ void BlackScholesGPU(float2 *__restrict d_CallResult,
                                                       float2 *__restrict d_PutResult,
                                                       float2 *__restrict d_StockPrice,
                                                       float2 *__restrict d_OptionStrike,
                                                       float2 *__restrict d_OptionYears,
                                                       float Riskfree,
                                                       float Volatility,
                                                       int   optN)
{
    ////Thread index
    // const int      tid = blockDim.x * blockIdx.x + threadIdx.x;
    ////Total number of threads in execution grid
    // const int THREAD_N = blockDim.x * gridDim.x;

    const int opt = blockDim.x * blockIdx.x + threadIdx.x;

    // Calculating 2 options per thread to increase ILP (instruction level
    // parallelism)
    if (opt < (optN / 2)) {
        float callResult1, callResult2;
        float putResult1, putResult2;
        BlackScholesBodyGPU(callResult1,
                            putResult1,
                            d_StockPrice[opt].x,
                            d_OptionStrike[opt].x,
                            d_OptionYears[opt].x,
                            Riskfree,
                            Volatility);
        BlackScholesBodyGPU(callResult2,
                            putResult2,
                            d_StockPrice[opt].y,
                            d_OptionStrike[opt].y,
                            d_OptionYears[opt].y,
                            Riskfree,
                            Volatility);
        d_CallResult[opt] = make_float2(callResult1, callResult2);
        d_PutResult[opt]  = make_float2(putResult1, putResult2);
    }
}
// ---- end upstream code ----

// ---- CPU reference: upstream BlackScholes_gold.cpp (double precision), lightly reformatted ----
static double CND(double d) {
  const double A1 = 0.31938153, A2 = -0.356563782, A3 = 1.781477937, A4 = -1.821255978, A5 = 1.330274429;
  const double RSQRT2PI = 0.39894228040143267793994605993438;
  double K = 1.0 / (1.0 + 0.2316419 * fabs(d));
  double cnd = RSQRT2PI * exp(-0.5 * d * d) * (K * (A1 + K * (A2 + K * (A3 + K * (A4 + K * A5)))));
  if (d > 0) cnd = 1.0 - cnd;
  return cnd;
}
static void BlackScholesBodyCPU(double& call, double& put, double S, double X, double T, double R, double V) {
  double sqrtT = sqrt(T);
  double d1 = (log(S / X) + (R + 0.5 * V * V) * T) / (V * sqrtT);
  double d2 = d1 - V * sqrtT;
  double CNDD1 = CND(d1), CNDD2 = CND(d2);
  double expRT = exp(-R * T);
  call = S * CNDD1 - X * expRT * CNDD2;
  put = X * expRT * (1.0 - CNDD2) - S * (1.0 - CNDD1);
}

// upstream BlackScholes.cu: uniformly distributed random float in [low, high]
static float RandFloat(float low, float high) {
  float t = (float)rand() / (float)RAND_MAX;
  return (1.0f - t) * low + t * high;
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "cs_black_scholes", "number of options (even; two per thread)");
  if (a.n % 2 != 0 || a.n > (1L << 30)) { fprintf(stderr, "cs_black_scholes: n must be even and <= 2^30\n"); return 2; }
  const int optN = (int)a.n;
  const float RISKFREE = 0.02f, VOLATILITY = 0.30f;
  std::vector<float> hS(optN), hX(optN), hT(optN), hCall(optN), hPut(optN);
  srand(5347);  // upstream seed
  for (int i = 0; i < optN; i++) {
    hS[i] = RandFloat(5.0f, 30.0f);
    hX[i] = RandFloat(1.0f, 100.0f);
    hT[i] = RandFloat(0.25f, 10.0f);
  }
  const size_t bytes = (size_t)optN * sizeof(float);
  float *d_Call, *d_Put, *d_S, *d_X, *d_T;
  CUDA_CHECK(cudaMalloc(&d_Call, bytes));
  CUDA_CHECK(cudaMalloc(&d_Put, bytes));
  CUDA_CHECK(cudaMalloc(&d_S, bytes));
  CUDA_CHECK(cudaMalloc(&d_X, bytes));
  CUDA_CHECK(cudaMalloc(&d_T, bytes));
  CUDA_CHECK(cudaMemcpy(d_S, hS.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_X, hX.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_T, hT.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_Call, 0xff, bytes));  // NaN until written
  CUDA_CHECK(cudaMemset(d_Put, 0xff, bytes));

  const int threads = a.block;
  const long blocks = ((long)(optN / 2) + threads - 1) / threads;  // upstream DIV_UP(OPT_N / 2, 128)
  auto launch = [&](cudaStream_t s) {
    BlackScholesGPU<<<blocks, threads, 0, s>>>((float2*)d_Call, (float2*)d_Put, (float2*)d_S, (float2*)d_X,
                                                (float2*)d_T, RISKFREE, VOLATILITY, optN);
  };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(hCall.data(), d_Call, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hPut.data(), d_Put, bytes, cudaMemcpyDeviceToHost));
    // Upstream pass criterion: L1 norm sum|gpu - cpu| / sum|cpu| < 1e-6 for the call prices.
    // We apply it to calls and use 1e-5 for puts (same formula, not checked upstream),
    // plus a max-abs-error sanity bound of 1e-2 (prices are up to ~100; intrinsics are
    // accurate to a few ulp, so typical max errors are ~1e-4).
    double dc = 0, rc_ = 0, dp = 0, rp = 0, maxd = 0;
    for (int i = 0; i < optN; i++) {
      double call, put;
      BlackScholesBodyCPU(call, put, hS[i], hX[i], hT[i], RISKFREE, VOLATILITY);
      if (!std::isfinite(hCall[i]) || !std::isfinite(hPut[i])) return false;
      double ec = fabs(hCall[i] - call), ep = fabs(hPut[i] - put);
      dc += ec; rc_ += fabs(call); dp += ep; rp += fabs(put);
      if (ec > maxd) maxd = ec;
      if (ep > maxd) maxd = ep;
    }
    double l1c = dc / rc_, l1p = dp / rp;
    if (!(l1c < 1e-6 && l1p < 1e-5 && maxd < 1e-2)) {
      fprintf(stderr, "L1 call %.3e  L1 put %.3e  max abs %.3e\n", l1c, l1p, maxd);
      return false;
    }
    return true;
  };
  int rc = bench::run("cs_black_scholes", a, blocks, launch, verify);
  cudaFree(d_Call); cudaFree(d_Put); cudaFree(d_S); cudaFree(d_X); cudaFree(d_T);
  return rc;
}
