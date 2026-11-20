// Checks the CPU references in kernels/novel/common/primes_host.h against known
// prime counts pi(N). Built and run by tests/test_reference_cpu.py (host only).
#include <cstdio>

#include "../kernels/novel/common/primes_host.h"

static int failures = 0;

static void check_pi(long N, u64 expected) {
  PrimeProblem P = make_problem(N, 1024);
  std::vector<unsigned int> bm = cpu_bitmap(P);
  u64 count = 1;  // the prime 2 is not in the odd-number bitmap
  for (u64 k = 0; k < P.nbits; k++)
    if (!((bm[k >> 5] >> (k & 31)) & 1u)) count++;
  if (count != expected) { printf("FAIL pi(%ld) = %llu, expected %llu\n", N, count, expected); failures++; }

  // text and per-word lengths must agree: len("2" + sum(len)) == text length
  std::vector<u64> len = cpu_len(P, bm);
  u64 total = 1;
  for (u64 x : len) total += x;
  std::string t = cpu_text(P, bm);
  if (t.size() != total) { printf("FAIL text length %zu vs %llu for N=%ld\n", t.size(), total, N); failures++; }
}

int main() {
  check_pi(10, 4);            // 2 3 5 7
  check_pi(100, 25);
  check_pi(1000000, 78498);
  check_pi(10000000, 664579);
  PrimeProblem P = make_problem(30, 1024);
  std::string t = cpu_text(P, cpu_bitmap(P));
  if (t != "2 3 5 7 11 13 17 19 23 29") { printf("FAIL text(30) = '%s'\n", t.c_str()); failures++; }
  if (failures == 0) printf("test_primes_host: all passed\n");
  return failures ? 1 : 0;
}
