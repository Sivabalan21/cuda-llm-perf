#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>
#include <thrust/scan.h>
#include <thrust/execution_policy.h>

typedef unsigned long long u64;

#define THREADS      256
#define SEG_WORDS    8192
#define SEG_BITS     (SEG_WORDS * 32)
#define SMALL_PRIME  1024

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                       \
                    cudaGetErrorString(err_), __FILE__, __LINE__);            \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

// bit k represents the odd number 2k+1
__device__ __forceinline__ unsigned int first_multiple(unsigned int p, unsigned int lo)
{
    unsigned int start = (p * p) >> 1;
    if (start >= lo) return start;
    unsigned int off = ((p >> 1) + p - lo % p) % p;
    return lo + off;
}

// each block sieves one segment in shared memory
__global__ void sieve_segments(unsigned int *bitmap, const unsigned int *primes,
                               int nprimes, int nsmall,
                               unsigned int nbits, unsigned int nwords)
{
    __shared__ unsigned int seg[SEG_WORDS];

    for (int i = threadIdx.x; i < SEG_WORDS; i += blockDim.x) seg[i] = 0;
    __syncthreads();

    unsigned int lo = blockIdx.x * SEG_BITS;
    unsigned int hi = min(lo + SEG_BITS, nbits);

    if (blockIdx.x == 0 && threadIdx.x == 0) atomicOr(&seg[0], 1u); // 1 is not prime

    // small primes: whole block works on one prime
    for (int i = 0; i < nsmall; i++) {
        unsigned int p = primes[i];
        unsigned int stride = p * blockDim.x;
        for (unsigned int k = first_multiple(p, lo) + threadIdx.x * p; k < hi; k += stride)
            atomicOr(&seg[(k - lo) >> 5], 1u << (k & 31));
    }

    // large primes: one prime per thread
    for (int i = nsmall + threadIdx.x; i < nprimes; i += blockDim.x) {
        unsigned int p = primes[i];
        for (unsigned int k = first_multiple(p, lo); k < hi; k += p)
            atomicOr(&seg[(k - lo) >> 5], 1u << (k & 31));
    }
    __syncthreads();

    unsigned int base = blockIdx.x * SEG_WORDS;
    for (int i = threadIdx.x; i < SEG_WORDS && base + i < nwords; i += blockDim.x)
        bitmap[base + i] = seg[i];
}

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

static u64 isqrt_u64(u64 n)
{
    u64 r = (u64)sqrt((double)n);
    while (r * r > n) r--;
    while ((r + 1) * (r + 1) <= n) r++;
    return r;
}

// odd primes up to sqrt(N)
static unsigned int *sieving_primes(u64 limit, int *count)
{
    char *crossed = (char *)calloc(limit + 1, 1);
    unsigned int *primes = (unsigned int *)malloc(sizeof(unsigned int) * (limit / 2 + 1));
    int n = 0;
    for (u64 p = 3; p <= limit; p += 2) {
        if (crossed[p]) continue;
        primes[n++] = (unsigned int)p;
        for (u64 m = p * p; m <= limit; m += 2 * p) crossed[m] = 1;
    }
    free(crossed);
    *count = n;
    return primes;
}

int main(int argc, char *argv[])
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s N\n", argv[0]);
        return 1;
    }
    u64 N = strtoull(argv[1], NULL, 10);

    unsigned int nbits  = (unsigned int)((N - 1) / 2 + 1);
    unsigned int nwords = (nbits + 31) / 32;
    unsigned int nblocks = (nbits + SEG_BITS - 1) / SEG_BITS;

    int nprimes;
    unsigned int *h_primes = sieving_primes(isqrt_u64(N), &nprimes);
    int nsmall = 0;
    while (nsmall < nprimes && h_primes[nsmall] <= SMALL_PRIME) nsmall++;

    unsigned int *d_primes = NULL, *d_bitmap = NULL;
    u64 *d_len = NULL;
    char *d_text = NULL;
    CUDA_CHECK(cudaMalloc(&d_primes, sizeof(unsigned int) * (nprimes > 0 ? nprimes : 1)));
    CUDA_CHECK(cudaMalloc(&d_bitmap, sizeof(unsigned int) * nwords));
    CUDA_CHECK(cudaMalloc(&d_len, sizeof(u64) * nwords));
    if (nprimes > 0)
        CUDA_CHECK(cudaMemcpy(d_primes, h_primes, sizeof(unsigned int) * nprimes,
                              cudaMemcpyHostToDevice));

    sieve_segments<<<nblocks, THREADS>>>(d_bitmap, d_primes, nprimes, nsmall, nbits, nwords);
    CUDA_CHECK(cudaGetLastError());

    // build the output text on the GPU: count, prefix sum, write
    unsigned int wblocks = (nwords + THREADS - 1) / THREADS;
    count_chars<<<wblocks, THREADS>>>(d_bitmap, nbits, nwords, d_len);
    CUDA_CHECK(cudaGetLastError());

    u64 last_len, last_off;
    CUDA_CHECK(cudaMemcpy(&last_len, d_len + nwords - 1, sizeof(u64), cudaMemcpyDeviceToHost));
    thrust::exclusive_scan(thrust::device, d_len, d_len + nwords, d_len);
    CUDA_CHECK(cudaMemcpy(&last_off, d_len + nwords - 1, sizeof(u64), cudaMemcpyDeviceToHost));
    u64 text_len = 1 + last_off + last_len;

    CUDA_CHECK(cudaMalloc(&d_text, text_len));
    CUDA_CHECK(cudaMemset(d_text, '2', 1));
    write_chars<<<wblocks, THREADS>>>(d_bitmap, nbits, nwords, d_len, d_text);
    CUDA_CHECK(cudaGetLastError());

    char *h_text = (char *)malloc(text_len);
    if (!h_text) { fprintf(stderr, "out of memory\n"); return 1; }
    CUDA_CHECK(cudaMemcpy(h_text, d_text, text_len, cudaMemcpyDeviceToHost));

    char fname[64];
    sprintf(fname, "prime%llu.txt", N);
    FILE *fp = fopen(fname, "wb");
    if (!fp) { perror(fname); return 1; }
    fwrite(h_text, 1, text_len, fp);
    fclose(fp);

    CUDA_CHECK(cudaFree(d_text));
    CUDA_CHECK(cudaFree(d_len));
    CUDA_CHECK(cudaFree(d_bitmap));
    CUDA_CHECK(cudaFree(d_primes));
    free(h_text);
    free(h_primes);

    cudaDeviceSynchronize();
    return 0;
}
