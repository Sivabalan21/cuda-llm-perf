// Host helpers shared by the cs_reduce* programs (first-level kernels of the
// NVIDIA cuda-samples "reduction" sample). New code, not from the sample.
//
// Input: n ints with values rand() & 0xFF, as in the sample's reduction.cpp
// (fixed seed here). Each kernel writes one partial sum per block; the CPU
// reference recomputes the per-block partial sums in 64-bit integers and the
// check is exact (integer addition is associative; the bounds below keep every
// partial far below INT_MAX).
#pragma once
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <vector>

namespace samples_reduction {

inline std::vector<int> make_input(size_t n) {
  std::vector<int> x(n);
  srand(12345);  // fixed seed: same inputs every run
  for (size_t i = 0; i < n; i++) x[i] = rand() & 0xFF;
  return x;
}

// upstream isPow2()
inline bool is_pow2(unsigned int x) { return ((x & (x - 1)) == 0); }

// Exit 2 (bad usage) unless block is one of the given sizes.
inline void require_block(int block, std::initializer_list<int> valid, const char* name) {
  for (int v : valid)
    if (v == block) return;
  fprintf(stderr, "%s: --block %d not supported (valid:", name, block);
  for (int v : valid) fprintf(stderr, " %d", v);
  fprintf(stderr, ")\n");
  std::exit(2);
}

// Block b reduces the elements in chunks [base, base + chunk) with
// base = b*chunk + k*step (k = 0, 1, ...), clipped to n.
//   reduce0/1/2: chunk = B,  step = n (one chunk)      reduce3: chunk = 2B, one chunk
//   reduce6 (n pow2): chunk = 2B, step = 2B*grid        reduce6 (else): chunk = B, step = B*grid
inline std::vector<long long> cpu_partials(const std::vector<int>& x, size_t n, size_t chunk,
                                           size_t step, long blocks) {
  std::vector<long long> p(blocks, 0);
  for (long b = 0; b < blocks; b++) {
    long long s = 0;
    for (size_t base = (size_t)b * chunk; base < n; base += step) {
      size_t end = base + chunk < n ? base + chunk : n;
      for (size_t i = base; i < end; i++) s += x[i];
      if (step == 0) break;
    }
    p[b] = s;
  }
  return p;
}

inline bool equal_partials(const std::vector<int>& got, const std::vector<long long>& want) {
  if (got.size() != want.size()) return false;
  for (size_t i = 0; i < got.size(); i++)
    if ((long long)got[i] != want[i]) {
      fprintf(stderr, "partial %zu: got %d want %lld\n", i, got[i], want[i]);
      return false;
    }
  return true;
}

}  // namespace samples_reduction
