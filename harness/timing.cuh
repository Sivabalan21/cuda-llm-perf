// cudaEvent timing harness: the runtime LABEL for every configuration.
//
// Two modes:
//   cold    : one launch per sample, L2 flushed before every launch
//             (flush is outside the timed region). Matches ncu's
//             --cache-control all, so "DRAM bytes" means the same thing.
//   batched : B back-to-back launches between one event pair, sample = t/B.
//             No flush between launches, so L2 is WARM. Used for kernels
//             too short to time one launch at a time (< ~10 us), where event
//             resolution (~0.5 us) and launch gaps dominate.
//
// time_auto() always runs cold; if the cold median is under
// Options::batch_threshold_us it also runs batched and returns both, so the
// label policy can be decided from data (step 8) instead of being baked in.
//
// Usage:
//   timing::L2Flusher flusher;
//   auto results = timing::time_auto([&](cudaStream_t s) {
//       my_kernel<<<grid, block, 0, s>>>(args...); }, opts, stream, flusher);
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "stats.h"

#define CUDA_CHECK(x)                                                             \
  do {                                                                            \
    cudaError_t e_ = (x);                                                         \
    if (e_ != cudaSuccess) {                                                      \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__,     \
              cudaGetErrorString(e_));                                            \
      std::exit(2);                                                               \
    }                                                                             \
  } while (0)

namespace timing {

struct Options {
  int warmup = 5;                    // untimed launches before measuring
  int reps = 50;                     // timed samples
  double batch_threshold_us = 10.0;  // cold median below this -> also run batched
  double batch_target_us = 2000.0;   // aim for this much GPU time per batch
  int batch_min = 10, batch_max = 1000;
};

struct Result {
  std::string mode;         // "cold" or "batched"
  bool l2_flushed = false;  // true only for cold
  int batch = 1;            // launches per sample
  Stats s;                  // per-launch microseconds
};

// Writes a buffer of 2x the L2 size, which evicts (and writes back) whatever
// the previous launch left in L2.
class L2Flusher {
 public:
  L2Flusher() {
    int dev = 0, l2 = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
    bytes_ = 2 * (size_t)l2;
    CUDA_CHECK(cudaMalloc(&buf_, bytes_));
  }
  ~L2Flusher() { cudaFree(buf_); }
  L2Flusher(const L2Flusher&) = delete;
  L2Flusher& operator=(const L2Flusher&) = delete;
  void flush(cudaStream_t s) { CUDA_CHECK(cudaMemsetAsync(buf_, (flip_++) & 1, bytes_, s)); }
  size_t bytes() const { return bytes_; }

 private:
  void* buf_ = nullptr;
  size_t bytes_ = 0;
  int flip_ = 0;
};

class EventPair {
 public:
  EventPair() { CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b)); }
  ~EventPair() { cudaEventDestroy(a); cudaEventDestroy(b); }
  float elapsed_us() {
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return ms * 1000.0f;
  }
  cudaEvent_t a, b;
};

template <typename Launch>
Result time_cold(Launch&& launch, const Options& o, cudaStream_t s, L2Flusher& fl) {
  for (int i = 0; i < o.warmup; ++i) {
    fl.flush(s);
    launch(s);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamSynchronize(s));

  EventPair ev;
  std::vector<double> t;
  t.reserve(o.reps);
  for (int i = 0; i < o.reps; ++i) {
    fl.flush(s);
    CUDA_CHECK(cudaEventRecord(ev.a, s));
    launch(s);
    CUDA_CHECK(cudaEventRecord(ev.b, s));
    t.push_back(ev.elapsed_us());
  }
  CUDA_CHECK(cudaGetLastError());
  Result r;
  r.mode = "cold";
  r.l2_flushed = true;
  r.batch = 1;
  r.s = compute_stats(t);
  return r;
}

template <typename Launch>
Result time_batched(Launch&& launch, const Options& o, cudaStream_t s, double est_us) {
  int b = (int)std::ceil(o.batch_target_us / (est_us > 0.1 ? est_us : 0.1));
  b = b < o.batch_min ? o.batch_min : (b > o.batch_max ? o.batch_max : b);

  for (int i = 0; i < o.warmup; ++i) launch(s);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamSynchronize(s));

  EventPair ev;
  std::vector<double> t;
  t.reserve(o.reps);
  for (int i = 0; i < o.reps; ++i) {
    CUDA_CHECK(cudaEventRecord(ev.a, s));
    for (int k = 0; k < b; ++k) launch(s);
    CUDA_CHECK(cudaEventRecord(ev.b, s));
    t.push_back(ev.elapsed_us() / b);
  }
  CUDA_CHECK(cudaGetLastError());
  Result r;
  r.mode = "batched";
  r.l2_flushed = false;
  r.batch = b;
  r.s = compute_stats(t);
  return r;
}

template <typename Launch>
std::vector<Result> time_auto(Launch&& launch, const Options& o, cudaStream_t s, L2Flusher& fl) {
  std::vector<Result> out;
  out.push_back(time_cold(launch, o, s, fl));
  if (out[0].s.median < o.batch_threshold_us)
    out.push_back(time_batched(launch, o, s, out[0].s.median));
  return out;
}

// One JSON object per result. `prefix` holds the caller's fields, e.g.
// "\"kernel\": \"vecadd\", \"n\": 1048576, \"block\": 256".
inline void print_json(FILE* f, const std::string& prefix, const Result& r, size_t flush_bytes) {
  const Stats& s = r.s;
  fprintf(f,
          "{%s, \"mode\": \"%s\", \"l2_flushed\": %s, \"batch\": %d, \"reps\": %d, "
          "\"median_us\": %.4f, \"q1_us\": %.4f, \"q3_us\": %.4f, \"iqr_us\": %.4f, "
          "\"mean_us\": %.4f, \"stdev_us\": %.4f, \"cv\": %.5f, \"min_us\": %.4f, \"max_us\": %.4f, "
          "\"l2_flush_bytes\": %zu}\n",
          prefix.c_str(), r.mode.c_str(), r.l2_flushed ? "true" : "false", r.batch, s.n, s.median,
          s.q1, s.q3, s.iqr, s.mean, s.stdev, s.cv, s.min, s.max, r.l2_flushed ? flush_bytes : (size_t)0);
}

}  // namespace timing
