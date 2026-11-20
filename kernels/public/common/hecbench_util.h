// Small host helpers shared by the HeCBench extracts in kernels/public/hb_*/.
// Host-only code: deterministic input generation, the project's 2D block
// mapping, and --block validation. No kernel code lives here.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

namespace hb {

// splitmix64: fast, deterministic, platform-independent (unlike rand()).
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  uint32_t u32() { return (uint32_t)(next() >> 32); }
  // uniform in [0, 1) with 24 random bits (exactly representable as float)
  float uniform() { return (float)(next() >> 40) * (1.0f / 16777216.0f); }
  // uniform in [lo, hi)
  float uniform(float lo, float hi) { return lo + (hi - lo) * uniform(); }
  double uniform_d() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
  // uniform integer in [0, n)
  uint64_t below(uint64_t n) { return next() % n; }
};

// Project convention for 2D thread blocks (threads per block -> x * y).
inline dim3 block2d(int threads) {
  switch (threads) {
    case 64: return dim3(8, 8);
    case 128: return dim3(16, 8);
    case 256: return dim3(16, 16);
    case 512: return dim3(32, 16);
    case 1024: return dim3(32, 32);
    default: return dim3(0, 0);
  }
}

// Exit with usage error (2) unless `block` is one of the `n` allowed values.
inline void require_block(const char* name, int block, const int* allowed, int n) {
  for (int i = 0; i < n; i++)
    if (allowed[i] == block) return;
  fprintf(stderr, "%s: --block %d not supported; allowed:", name, block);
  for (int i = 0; i < n; i++) fprintf(stderr, " %d", allowed[i]);
  fprintf(stderr, "\n");
  std::exit(2);
}

inline void require_block_std(const char* name, int block) {
  static const int k[] = {64, 128, 256, 512, 1024};
  require_block(name, block, k, 5);
}

// Exit with usage error (2) if `cond` is false.
inline void require(bool cond, const char* name, const char* msg) {
  if (!cond) {
    fprintf(stderr, "%s: %s\n", name, msg);
    std::exit(2);
  }
}

}  // namespace hb
