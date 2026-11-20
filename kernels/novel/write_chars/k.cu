// One thread per bitmap word: writes " p" for each prime in the word at that
// word's offset in the output text. Scattered, variable-length byte writes
// (uncoalesced) and a data-dependent loop (divergence).
// Origin: kernels/own_coursework/primenum.cu, kernel write_chars (unchanged).
// Inputs built on the host before timing: the prime bitmap and the per-word
// offsets (exclusive scan of the count_chars lengths; the assignment used
// thrust::exclusive_scan, which is library code and is not part of this kernel).
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/novel/write_chars/k.cu -o build/novel/write_chars
// Run:   build/novel/write_chars --n N --block B   (N = range: primes up to N)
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

// one thread per word: write " p" for each prime, starting at this word's offset
__global__ void write_chars(const unsigned int *bitmap, unsigned int nbits, unsigned int nwords,
                            const u64 *offset, char *text)
{
    unsigned int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= nwords) return;

    unsigned int bits = prime_bits(bitmap, w, nbits);
    char *out = text + 1 + offset[w];   // text[0] is the '2'
    while (bits) {
        int b = __ffs(bits) - 1;
        bits &= bits - 1;
        unsigned int n = 2 * (w * 32 + b) + 1;
        int nd = num_digits(n);
        out[0] = ' ';
        for (int i = nd; i > 0; i--) { out[i] = (char)('0' + n % 10); n /= 10; }
        out += nd + 1;
    }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "write_chars", "range: write all primes up to N (3 .. 2^32-1)");
  PrimeProblem P = make_problem(a.n, 1024);
  std::vector<unsigned int> bm = cpu_bitmap(P);
  std::vector<u64> len = cpu_len(P, bm), off(P.nwords);
  u64 run_sum = 0;
  for (unsigned int w = 0; w < P.nwords; w++) { off[w] = run_sum; run_sum += len[w]; }  // exclusive scan
  const u64 text_len = 1 + run_sum;
  const long wblocks = ((long)P.nwords + a.block - 1) / a.block;

  unsigned int* d_bitmap;
  u64* d_off;
  char* d_text;
  CUDA_CHECK(cudaMalloc(&d_bitmap, sizeof(unsigned int) * P.nwords));
  CUDA_CHECK(cudaMalloc(&d_off, sizeof(u64) * P.nwords));
  CUDA_CHECK(cudaMalloc(&d_text, text_len));
  CUDA_CHECK(cudaMemcpy(d_bitmap, bm.data(), sizeof(unsigned int) * P.nwords, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_off, off.data(), sizeof(u64) * P.nwords, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_text, '#', text_len));
  CUDA_CHECK(cudaMemset(d_text, '2', 1));

  auto launch = [&](cudaStream_t s) {
    write_chars<<<wblocks, a.block, 0, s>>>(d_bitmap, P.nbits, P.nwords, d_off, d_text);
  };
  auto verify = [&]() {
    std::string got(text_len, '\0');
    CUDA_CHECK(cudaMemcpy(&got[0], d_text, text_len, cudaMemcpyDeviceToHost));
    return got == cpu_text(P, bm);
  };
  char extra[96];
  snprintf(extra, sizeof extra, "\"nwords\": %u, \"text_bytes\": %llu", P.nwords, text_len);
  int rc = bench::run("write_chars", a, wblocks, launch, verify, extra);
  cudaFree(d_bitmap); cudaFree(d_off); cudaFree(d_text);
  return rc;
}
