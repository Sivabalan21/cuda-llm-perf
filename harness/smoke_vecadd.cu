// Smoke test for harness/timing.cuh: c[i] = a[i] + b[i].
//
// Build: nvcc -O3 -arch=sm_75 -I harness harness/smoke_vecadd.cu -o build/smoke_vecadd
// Usage: build/smoke_vecadd --n N [--block B] [--reps R] [--warmup W]
//        build/smoke_vecadd --help
// Prints one JSON line per timing mode on stdout; exit code 1 on a wrong result.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "timing.cuh"

__global__ void vecadd(const float* __restrict__ a, const float* __restrict__ b,
                       float* __restrict__ c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

static void usage() {
  printf("usage: smoke_vecadd --n N [--block B=256] [--reps R=50] [--warmup W=5]\n"
         "Times vecadd with harness/timing.cuh; prints JSON lines (cold, and batched if short).\n");
}

int main(int argc, char** argv) {
  long n = -1;
  int block = 256;
  timing::Options opt;
  for (int i = 1; i < argc; ++i) {
    auto next = [&](const char* name) {
      if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", name); std::exit(2); }
      return argv[++i];
    };
    if (!strcmp(argv[i], "--n")) n = atol(next("--n"));
    else if (!strcmp(argv[i], "--block")) block = atoi(next("--block"));
    else if (!strcmp(argv[i], "--reps")) opt.reps = atoi(next("--reps"));
    else if (!strcmp(argv[i], "--warmup")) opt.warmup = atoi(next("--warmup"));
    else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { usage(); return 0; }
    else { fprintf(stderr, "unknown argument %s\n", argv[i]); usage(); return 2; }
  }
  if (n <= 0 || n > (1L << 30) || block <= 0 || block > 1024) { usage(); return 2; }

  std::vector<float> ha(n), hb(n), hc(n);
  for (long i = 0; i < n; ++i) { ha[i] = 0.5f * (float)(i % 1000); hb[i] = (float)(i % 7); }

  float *a, *b, *c;
  size_t bytes = n * sizeof(float);
  CUDA_CHECK(cudaMalloc(&a, bytes));
  CUDA_CHECK(cudaMalloc(&b, bytes));
  CUDA_CHECK(cudaMalloc(&c, bytes));
  CUDA_CHECK(cudaMemcpy(a, ha.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(b, hb.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(c, 0, bytes));

  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreate(&s));
  timing::L2Flusher flusher;
  int grid = (int)((n + block - 1) / block);
  auto launch = [&](cudaStream_t st) { vecadd<<<grid, block, 0, st>>>(a, b, c, (int)n); };

  auto results = timing::time_auto(launch, opt, s, flusher);

  CUDA_CHECK(cudaMemcpy(hc.data(), c, bytes, cudaMemcpyDeviceToHost));
  long bad = 0;
  for (long i = 0; i < n; ++i)
    if (hc[i] != ha[i] + hb[i]) ++bad;

  char prefix[256];
  snprintf(prefix, sizeof prefix,
           "\"kernel\": \"vecadd\", \"n\": %ld, \"block\": %d, \"grid\": %d, \"bytes_moved\": %zu, \"correct\": %s",
           n, block, grid, 3 * bytes, bad == 0 ? "true" : "false");
  for (auto& r : results) timing::print_json(stdout, prefix, r, flusher.bytes());

  cudaFree(a); cudaFree(b); cudaFree(c);
  cudaStreamDestroy(s);
  if (bad) { fprintf(stderr, "WRONG RESULT: %ld mismatches\n", bad); return 1; }
  return 0;
}
