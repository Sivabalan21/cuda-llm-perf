// One thread per bitmap word: number of output characters (" p") its primes need.
// Data-dependent loop over set bits (__ffs) -> divergence; 64-bit output per word.
// Origin: kernels/own_coursework/primenum.cu, kernel count_chars (unchanged).
// Input: the prime bitmap, built on the host before timing (in the assignment it
// came from sieve_segments).
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/novel/count_chars/k.cu -o build/novel/count_chars
// Run:   build/novel/count_chars --n N --block B   (N = range of the bitmap: numbers up to N)
#include "bench_util.cuh"
#include "../common/primes_host.h"

// set bits = primes in word w (bits past the end of the range are masked off)
__device__ __forceinline__ unsigned int prime_bits(const unsigned int *bitmap, unsigned int w,
                                                   unsigned int nbits)
{
    unsigned int bits = ~bitmap[w];
    unsigned int first = w * 32;
    if (nbits - first < 32) bits &= (1u << (nbits - first)) - 1;
    return bits;
}

__device__ __forceinline__ int num_digits(unsigned int n)
{
    int d = 1;
    while (n >= 10) { n /= 10; d++; }
    return d;
}

// one thread per word: number of characters its primes take in the output (" p" each)
__global__ void count_chars(const unsigned int *bitmap, unsigned int nbits, unsigned int nwords,
                            u64 *len)
{
    unsigned int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= nwords) return;

    unsigned int bits = prime_bits(bitmap, w, nbits);
    u64 total = 0;
    while (bits) {
        int b = __ffs(bits) - 1;
        bits &= bits - 1;
        total += 1 + num_digits(2 * (w * 32 + b) + 1);
    }
    len[w] = total;
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "count_chars", "range of the prime bitmap: numbers up to N (3 .. 2^32-1)");
  PrimeProblem P = make_problem(a.n, 1024);
  std::vector<unsigned int> bm = cpu_bitmap(P);
  const long wblocks = ((long)P.nwords + a.block - 1) / a.block;

  unsigned int* d_bitmap;
  u64* d_len;
  CUDA_CHECK(cudaMalloc(&d_bitmap, sizeof(unsigned int) * P.nwords));
  CUDA_CHECK(cudaMalloc(&d_len, sizeof(u64) * P.nwords));
  CUDA_CHECK(cudaMemcpy(d_bitmap, bm.data(), sizeof(unsigned int) * P.nwords, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_len, 0xff, sizeof(u64) * P.nwords));

  auto launch = [&](cudaStream_t s) {
    count_chars<<<wblocks, a.block, 0, s>>>(d_bitmap, P.nbits, P.nwords, d_len);
  };
  auto verify = [&]() {
    std::vector<u64> got(P.nwords);
    CUDA_CHECK(cudaMemcpy(got.data(), d_len, sizeof(u64) * P.nwords, cudaMemcpyDeviceToHost));
    return got == cpu_len(P, bm);
  };
  char extra[64];
  snprintf(extra, sizeof extra, "\"nwords\": %u", P.nwords);
  int rc = bench::run("count_chars", a, wblocks, launch, verify, extra);
  cudaFree(d_bitmap); cudaFree(d_len);
  return rc;
}
