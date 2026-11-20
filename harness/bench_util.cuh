// Shared command line + output for every benchmark program in kernels/.
//
// Every program accepts:
//   --n N         problem size (meaning documented in the kernel's meta.yaml)
//   --block B     threads per block
//   --reps R      timed samples (default 50)
//   --warmup W    untimed launches (default 5)
//   --check       launch once, verify against the CPU reference, no timing
//   --help
// and prints one JSON line per timing mode (see timing.cuh), or one line with
// "mode": "check" in --check mode. Exit code: 0 ok, 1 wrong result, 2 bad usage.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "timing.cuh"

namespace bench {

struct Args {
  long n = -1;
  int block = 256;
  bool check_only = false;
  timing::Options opt;
};

inline Args parse(int argc, char** argv, const char* name, const char* n_meaning) {
  Args a;
  auto usage = [&]() {
    printf("usage: %s --n N --block B [--reps R=50] [--warmup W=5] [--check]\n"
           "  N = %s\n"
           "Prints JSON lines (cold timing, plus batched if the kernel is < 10 us).\n"
           "--check: one launch + CPU verification only.\n", name, n_meaning);
  };
  for (int i = 1; i < argc; ++i) {
    auto next = [&]() {
      if (i + 1 >= argc) { usage(); std::exit(2); }
      return argv[++i];
    };
    if (!strcmp(argv[i], "--n")) a.n = atol(next());
    else if (!strcmp(argv[i], "--block")) a.block = atoi(next());
    else if (!strcmp(argv[i], "--reps")) a.opt.reps = atoi(next());
    else if (!strcmp(argv[i], "--warmup")) a.opt.warmup = atoi(next());
    else if (!strcmp(argv[i], "--check")) a.check_only = true;
    else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { usage(); std::exit(0); }
    else { fprintf(stderr, "unknown argument %s\n", argv[i]); usage(); std::exit(2); }
  }
  if (a.n <= 0 || a.block <= 0 || a.block > 1024) { usage(); std::exit(2); }
  return a;
}

// Runs the benchmark: either one checked launch, or full timing. `verify`
// returns true if the device result matches the CPU reference.
template <typename Launch, typename Verify>
int run(const char* kernel, const Args& a, long grid, Launch&& launch, Verify&& verify,
        const std::string& extra_json = "") {
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreate(&s));
  std::vector<timing::Result> res;
  size_t flush_bytes = 0;
  if (a.check_only) {
    launch(s);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(s));
  } else {
    timing::L2Flusher fl;
    flush_bytes = fl.bytes();
    res = timing::time_auto(launch, a.opt, s, fl);
    CUDA_CHECK(cudaStreamSynchronize(s));
  }
  bool ok = verify();
  char prefix[1024];
  snprintf(prefix, sizeof prefix, "\"kernel\": \"%s\", \"n\": %ld, \"block\": %d, \"grid\": %ld, \"correct\": %s%s%s",
           kernel, a.n, a.block, grid, ok ? "true" : "false", extra_json.empty() ? "" : ", ", extra_json.c_str());
  if (a.check_only) printf("{%s, \"mode\": \"check\"}\n", prefix);
  for (auto& r : res) timing::print_json(stdout, prefix, r, flush_bytes);
  fflush(stdout);
  cudaStreamDestroy(s);
  if (!ok) fprintf(stderr, "%s: WRONG RESULT (n=%ld block=%d)\n", kernel, a.n, a.block);
  return ok ? 0 : 1;
}

inline bool close_rel(double got, double want, double rtol, double atol = 0.0) {
  double d = got > want ? got - want : want - got;
  double m = want < 0 ? -want : want;
  return d <= atol + rtol * m;
}

}  // namespace bench
