// Variant of sieve_shared: same segmented sieve, but every atomicOr goes
// directly to the GLOBAL bitmap (no shared-memory segment, no final copy).
// Origin: own variant of kernels/own_coursework/primenum.cu sieve_segments.
// The bitmap is zeroed once before timing; the kernel only sets bits, so
// repeated launches give the same result.
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/novel/sieve_global/k.cu -o build/novel/sieve_global
// Run:   build/novel/sieve_global --n N --block B   (N = sieve all numbers up to N)
#include "bench_util.cuh"
#include "../common/primes_host.h"

#define SEG_WORDS    8192
#define SEG_BITS     (SEG_WORDS * 32)
#define SMALL_PRIME  1024

// bit k represents the odd number 2k+1
__device__ __forceinline__ unsigned int first_multiple(unsigned int p, unsigned int lo)
{
    unsigned int start = (p * p) >> 1;
    if (start >= lo) return start;
    unsigned int off = ((p >> 1) + p - lo % p) % p;
    return lo + off;
}

// each block sieves one segment, marking bits directly in global memory
__global__ void sieve_segments_global(unsigned int *bitmap, const unsigned int *primes,
                                      int nprimes, int nsmall,
                                      unsigned int nbits, unsigned int nwords)
{
    unsigned int lo = blockIdx.x * SEG_BITS;
    unsigned int hi = min(lo + SEG_BITS, nbits);

    if (blockIdx.x == 0 && threadIdx.x == 0) atomicOr(&bitmap[0], 1u); // 1 is not prime

    // small primes: whole block works on one prime
    for (int i = 0; i < nsmall; i++) {
        unsigned int p = primes[i];
        unsigned int stride = p * blockDim.x;
        for (unsigned int k = first_multiple(p, lo) + threadIdx.x * p; k < hi; k += stride)
            atomicOr(&bitmap[k >> 5], 1u << (k & 31));
    }

    // large primes: one prime per thread
    for (int i = nsmall + threadIdx.x; i < nprimes; i += blockDim.x) {
        unsigned int p = primes[i];
        for (unsigned int k = first_multiple(p, lo); k < hi; k += p)
            atomicOr(&bitmap[k >> 5], 1u << (k & 31));
    }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "sieve_global", "upper end of the range to sieve (3 .. 2^32-1)");
  PrimeProblem P = make_problem(a.n, SMALL_PRIME);
  const int nprimes = (int)P.primes.size();
  const unsigned int nblocks = (P.nbits + SEG_BITS - 1) / SEG_BITS;

  unsigned int *d_primes, *d_bitmap;
  CUDA_CHECK(cudaMalloc(&d_primes, sizeof(unsigned int) * (nprimes > 0 ? nprimes : 1)));
  CUDA_CHECK(cudaMalloc(&d_bitmap, sizeof(unsigned int) * P.nwords));
  if (nprimes > 0)
    CUDA_CHECK(cudaMemcpy(d_primes, P.primes.data(), sizeof(unsigned int) * nprimes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_bitmap, 0, sizeof(unsigned int) * P.nwords));

  auto launch = [&](cudaStream_t s) {
    sieve_segments_global<<<nblocks, a.block, 0, s>>>(d_bitmap, d_primes, nprimes, P.nsmall, P.nbits, P.nwords);
  };
  auto verify = [&]() {
    std::vector<unsigned int> got(P.nwords);
    CUDA_CHECK(cudaMemcpy(got.data(), d_bitmap, sizeof(unsigned int) * P.nwords, cudaMemcpyDeviceToHost));
    return got == cpu_bitmap(P);
  };
  char extra[128];
  snprintf(extra, sizeof extra, "\"nprimes\": %d, \"nsmall\": %d, \"seg_words\": %d", nprimes, P.nsmall, SEG_WORDS);
  int rc = bench::run("sieve_global", a, nblocks, launch, verify, extra);
  cudaFree(d_primes); cudaFree(d_bitmap);
  return rc;
}
