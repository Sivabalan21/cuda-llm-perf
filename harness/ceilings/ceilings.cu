// Empirical ceilings for the roofline: DRAM bandwidth (STREAM-style copy /
// scale / add / triad), FP32 and FP64 FMA throughput, and launch overhead.
// Timed with harness/timing.cuh (cold mode, i.e. the same conditions as the
// runtime labels). Written for this project instead of BabelStream/mixbench so
// nothing extra has to be downloaded or built on CIMS.
//
// Build: nvcc -O3 -arch=sm_75 -I harness harness/ceilings/ceilings.cu -o build/ceilings
// Usage: build/ceilings [--n N] [--iters32 I] [--reps R] [--help]
// Output: one JSON line per (kernel, block) on stdout. Exit 1 on a wrong result.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "timing.cuh"

// ---- bandwidth kernels (one element per thread, float) ----
__global__ void stream_copy(const float* __restrict__ a, float* __restrict__ c, long n) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i];
}
__global__ void stream_scale(float* __restrict__ b, const float* __restrict__ c, float s, long n) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) b[i] = s * c[i];
}
__global__ void stream_add(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, long n) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
__global__ void stream_triad(float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ c,
                             float s, long n) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] = b[i] + s * c[i];
}

// ---- compute kernels: ACC independent FMA chains per thread (ILP) ----
#define ACC 8
__global__ void fma_f32(float* out, int iters, float mul, float add) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  float x[ACC];
#pragma unroll
  for (int k = 0; k < ACC; ++k) x[k] = tid * 1e-7f + k;
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int k = 0; k < ACC; ++k) x[k] = fmaf(x[k], mul, add);
  }
  float s = 0;
#pragma unroll
  for (int k = 0; k < ACC; ++k) s += x[k];
  out[tid] = s;
}
__global__ void fma_f64(double* out, int iters, double mul, double add) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  double x[ACC];
#pragma unroll
  for (int k = 0; k < ACC; ++k) x[k] = tid * 1e-7 + k;
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int k = 0; k < ACC; ++k) x[k] = fma(x[k], mul, add);
  }
  double s = 0;
#pragma unroll
  for (int k = 0; k < ACC; ++k) s += x[k];
  out[tid] = s;
}

__global__ void empty_kernel() {}

static void emit(const char* kernel, int block, long grid, double flops, double bytes,
                 const timing::Result& r, size_t flush_bytes, bool ok) {
  char prefix[512];
  double us = r.s.median;
  snprintf(prefix, sizeof prefix,
           "\"kernel\": \"%s\", \"block\": %d, \"grid\": %ld, \"flops\": %.0f, \"bytes\": %.0f, "
           "\"gflops\": %.3f, \"gbs\": %.3f, \"correct\": %s",
           kernel, block, grid, flops, bytes, flops / (us * 1e3), bytes / (us * 1e3), ok ? "true" : "false");
  timing::print_json(stdout, prefix, r, flush_bytes);
  fflush(stdout);
}

int main(int argc, char** argv) {
  long n = 1L << 26;  // 256 MiB per array: ~46x L2
  int iters32 = 16384;
  timing::Options opt;
  for (int i = 1; i < argc; ++i) {
    auto next = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value\n"); std::exit(2); } return argv[++i]; };
    if (!strcmp(argv[i], "--n")) n = atol(next());
    else if (!strcmp(argv[i], "--iters32")) iters32 = atoi(next());
    else if (!strcmp(argv[i], "--reps")) opt.reps = atoi(next());
    else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
      printf("usage: ceilings [--n N=2^26] [--iters32 I=16384] [--reps R=50]\n"
             "Measures DRAM bandwidth, FP32/FP64 FMA throughput and launch overhead; prints JSON lines.\n");
      return 0;
    } else { fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
  }

  int dev = 0, sms = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreate(&s));
  timing::L2Flusher fl;
  bool all_ok = true;

  // ---- bandwidth ----
  float *a, *b, *c;
  size_t bytes = n * sizeof(float);
  CUDA_CHECK(cudaMalloc(&a, bytes));
  CUDA_CHECK(cudaMalloc(&b, bytes));
  CUDA_CHECK(cudaMalloc(&c, bytes));
  const float scalar = 0.4f;
  for (int block : {256, 1024}) {
    long grid = (n + block - 1) / block;
    // Re-initialise so every kernel sees known values: a=1, b=2, c=0.
    auto init = [&]() {
      std::vector<float> h(n);
      for (long i = 0; i < n; ++i) h[i] = 1.0f;
      CUDA_CHECK(cudaMemcpy(a, h.data(), bytes, cudaMemcpyHostToDevice));
      for (long i = 0; i < n; ++i) h[i] = 2.0f;
      CUDA_CHECK(cudaMemcpy(b, h.data(), bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(c, 0, bytes));
    };
    auto check = [&](const float* d, float expect) {
      float h[3];
      long idx[3] = {0, n / 2, n - 1};
      bool ok = true;
      for (int k = 0; k < 3; ++k) {
        CUDA_CHECK(cudaMemcpy(&h[k], d + idx[k], sizeof(float), cudaMemcpyDeviceToHost));
        ok = ok && std::fabs(h[k] - expect) < 1e-5f;
      }
      return ok;
    };
    init();
    auto r = timing::time_cold([&](cudaStream_t st) { stream_copy<<<grid, block, 0, st>>>(a, c, n); }, opt, s, fl);
    bool ok = check(c, 1.0f); all_ok &= ok;                                   // c = a = 1
    emit("stream_copy", block, grid, 0, 2.0 * bytes, r, fl.bytes(), ok);
    r = timing::time_cold([&](cudaStream_t st) { stream_scale<<<grid, block, 0, st>>>(b, c, scalar, n); }, opt, s, fl);
    ok = check(b, scalar * 1.0f); all_ok &= ok;                               // b = s*c = 0.4
    emit("stream_scale", block, grid, (double)n, 2.0 * bytes, r, fl.bytes(), ok);
    r = timing::time_cold([&](cudaStream_t st) { stream_add<<<grid, block, 0, st>>>(a, b, c, n); }, opt, s, fl);
    ok = check(c, 1.0f + scalar); all_ok &= ok;                               // c = a+b = 1.4
    emit("stream_add", block, grid, (double)n, 3.0 * bytes, r, fl.bytes(), ok);
    r = timing::time_cold([&](cudaStream_t st) { stream_triad<<<grid, block, 0, st>>>(a, b, c, scalar, n); }, opt, s, fl);
    ok = check(a, scalar + scalar * (1.0f + scalar)); all_ok &= ok;           // a = b + s*c = 0.96
    emit("stream_triad", block, grid, 2.0 * n, 3.0 * bytes, r, fl.bytes(), ok);
  }
  cudaFree(a); cudaFree(b); cudaFree(c);

  // ---- compute ----
  const int block = 256;
  const long grid = (long)sms * 16;  // 4 resident blocks/SM x 4 waves
  const long threads = grid * block;
  float* o32;
  double* o64;
  CUDA_CHECK(cudaMalloc(&o32, threads * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&o64, threads * sizeof(double)));
  {
    auto r = timing::time_cold([&](cudaStream_t st) { fma_f32<<<grid, block, 0, st>>>(o32, iters32, 0.999999f, 1e-6f); }, opt, s, fl);
    float h;
    CUDA_CHECK(cudaMemcpy(&h, o32, sizeof h, cudaMemcpyDeviceToHost));
    bool ok = std::isfinite(h); all_ok &= ok;
    emit("fma_f32", block, grid, 2.0 * ACC * (double)iters32 * threads, threads * 4.0, r, fl.bytes(), ok);
  }
  {
    int iters64 = iters32 / 32 > 0 ? iters32 / 32 : 1;  // Turing FP64 is 1/32 of FP32
    auto r = timing::time_cold([&](cudaStream_t st) { fma_f64<<<grid, block, 0, st>>>(o64, iters64, 0.999999, 1e-6); }, opt, s, fl);
    double h;
    CUDA_CHECK(cudaMemcpy(&h, o64, sizeof h, cudaMemcpyDeviceToHost));
    bool ok = std::isfinite(h); all_ok &= ok;
    emit("fma_f64", block, grid, 2.0 * ACC * (double)iters64 * threads, threads * 8.0, r, fl.bytes(), ok);
  }
  cudaFree(o32); cudaFree(o64);

  // ---- launch overhead (empty kernel): cold and batched ----
  for (auto& r : timing::time_auto([&](cudaStream_t st) { empty_kernel<<<1, 32, 0, st>>>(); }, opt, s, fl))
    emit("empty", 32, 1, 0, 0, r, fl.bytes(), true);

  cudaStreamDestroy(s);
  if (!all_ok) { fprintf(stderr, "WRONG RESULT in a ceiling kernel\n"); return 1; }
  return 0;
}
