// Host-side helpers shared by the prime kernels (sieve_shared, sieve_global,
// count_chars, write_chars). isqrt_u64 and sieving_primes are copied from
// kernels/own_coursework/primenum.cu; the cpu_* functions are CPU references
// used only to verify GPU results.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

typedef unsigned long long u64;

struct PrimeProblem {
  u64 N;
  unsigned int nbits, nwords;
  std::vector<unsigned int> primes;  // odd primes up to sqrt(N)
  int nsmall;                        // primes <= SMALL_PRIME
};

static inline u64 isqrt_u64(u64 n) {
  u64 r = (u64)sqrt((double)n);
  while (r * r > n) r--;
  while ((r + 1) * (r + 1) <= n) r++;
  return r;
}

// odd primes up to sqrt(N)
static inline std::vector<unsigned int> sieving_primes(u64 limit) {
  std::vector<char> crossed(limit + 1, 0);
  std::vector<unsigned int> primes;
  for (u64 p = 3; p <= limit; p += 2) {
    if (crossed[p]) continue;
    primes.push_back((unsigned int)p);
    for (u64 m = p * p; m <= limit; m += 2 * p) crossed[m] = 1;
  }
  return primes;
}

static inline PrimeProblem make_problem(long N, unsigned int small_prime) {
  if (N < 3 || N > 4294967295L) {
    fprintf(stderr, "N must be in [3, 2^32-1]\n");
    std::exit(2);
  }
  PrimeProblem P;
  P.N = (u64)N;
  P.nbits = (unsigned int)((P.N - 1) / 2 + 1);  // bit k represents the odd number 2k+1
  P.nwords = (P.nbits + 31) / 32;
  P.primes = sieving_primes(isqrt_u64(P.N));
  P.nsmall = 0;
  while (P.nsmall < (int)P.primes.size() && P.primes[P.nsmall] <= small_prime) P.nsmall++;
  return P;
}

// CPU reference bitmap: bit set = composite (or 1).
static inline std::vector<unsigned int> cpu_bitmap(const PrimeProblem& P) {
  std::vector<unsigned int> bm(P.nwords, 0);
  bm[0] |= 1u;
  for (unsigned int p : P.primes)
    for (u64 k = ((u64)p * p) >> 1; k < P.nbits; k += p) bm[k >> 5] |= 1u << (k & 31);
  return bm;
}

static inline int cpu_num_digits(unsigned int n) {
  int d = 1;
  while (n >= 10) { n /= 10; d++; }
  return d;
}

// CPU reference of count_chars: characters (" p") per bitmap word.
static inline std::vector<u64> cpu_len(const PrimeProblem& P, const std::vector<unsigned int>& bm) {
  std::vector<u64> len(P.nwords, 0);
  for (unsigned int w = 0; w < P.nwords; w++)
    for (int bit = 0; bit < 32; bit++) {
      u64 k = (u64)w * 32 + bit;
      if (k >= P.nbits || (bm[w] >> bit) & 1u) continue;
      len[w] += 1 + cpu_num_digits((unsigned int)(2 * k + 1));
    }
  return len;
}

// CPU reference of the full output text "2 3 5 7 ...", built directly from the bitmap.
static inline std::string cpu_text(const PrimeProblem& P, const std::vector<unsigned int>& bm) {
  std::string t = "2";
  char buf[16];
  for (u64 k = 0; k < P.nbits; k++)
    if (!((bm[k >> 5] >> (k & 31)) & 1u)) {
      snprintf(buf, sizeof buf, " %llu", 2 * k + 1);
      t += buf;
    }
  return t;
}
