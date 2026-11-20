// Bob Jenkins' lookup3 "hashlittle" hash of n keys of 0..60 bytes (each key
// padded to 64 bytes): one thread per key, a data-dependent number of 12-byte
// mix() rounds (integer add/xor/rotate), then final(). Each thread reads its own
// 64-byte record (uint3 loads strided by 64 B across the warp).
// Origin: HeCBench jenkins-hash-cuda/main.cu @ 4426c9fbdbb5e54b3776bf04a72774f8da4973b3,
// kernel jk3_hash_kernel (+ mixRemainder, mix/final/rot macros) (BSD-3-Clause;
// Copyright (c) 2020 Argonne National Laboratory, 2020- Oak Ridge National
// Laboratory (Zheming Jin); lookup3 itself is public domain, by Bob Jenkins).
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/public/hb_jenkins_hash/k.cu -o build/public/hb_jenkins_hash
// Run:   build/public/hb_jenkins_hash --n N --block B   (N = number of keys; 76 B per key)
#include <cstring>
#include <vector>

#include "bench_util.cuh"
#include "../common/hecbench_util.h"

// NOTE: these macros (rot, mix, final) are defined AFTER all standard headers,
// because "final" is also a C++ identifier used inside library headers.

#define rot(x,k) (((x)<<(k)) | ((x)>>(32-(k))))

/*
   -------------------------------------------------------------------------------
   mix -- mix 3 32-bit values reversibly.
   (full description in upstream main.cu / lookup3.c)
   -------------------------------------------------------------------------------
 */
#define mix(a,b,c) \
{ \
  a -= c;  a ^= rot(c, 4);  c += b; \
  b -= a;  b ^= rot(a, 6);  a += c; \
  c -= b;  c ^= rot(b, 8);  b += a; \
  a -= c;  a ^= rot(c,16);  c += b; \
  b -= a;  b ^= rot(a,19);  a += c; \
  c -= b;  c ^= rot(b, 4);  b += a; \
}

/*
   -------------------------------------------------------------------------------
   final -- final mixing of 3 32-bit values (a,b,c) into c
   (full description in upstream main.cu / lookup3.c)
   -------------------------------------------------------------------------------
 */
#define final(a,b,c) \
{ \
  c ^= b; c -= rot(b,14); \
  a ^= c; a -= rot(c,11); \
  b ^= a; b -= rot(a,25); \
  c ^= b; c -= rot(b,16); \
  a ^= c; a -= rot(c,4);  \
  b ^= a; b -= rot(a,14); \
  c ^= b; c -= rot(b,24); \
}


__device__ __host__
unsigned int mixRemainder(unsigned int a,
    unsigned int b,
    unsigned int c,
    unsigned int k0,
    unsigned int k1,
    unsigned int k2,
    unsigned int length )
{
  switch(length)
  {
    case 12: c+=k2; b+=k1; a+=k0; break;
    case 11: c+=k2&0xffffff; b+=k1; a+=k0; break;
    case 10: c+=k2&0xffff; b+=k1; a+=k0; break;
    case 9 : c+=k2&0xff; b+=k1; a+=k0; break;
    case 8 : b+=k1; a+=k0; break;
    case 7 : b+=k1&0xffffff; a+=k0; break;
    case 6 : b+=k1&0xffff; a+=k0; break;
    case 5 : b+=k1&0xff; a+=k0; break;
    case 4 : a+=k0; break;
    case 3 : a+=k0&0xffffff; break;
    case 2 : a+=k0&0xffff; break;
    case 1 : a+=k0&0xff; break;
    case 0 : return c;              /* zero length strings require no mixing */
  }

  final(a,b,c);
  return c;
}

// Host reference: upstream's CPU hashlittle (copied verbatim).
unsigned int hashlittle( const void *key, size_t length, unsigned int initval)
{
  unsigned int a,b,c;                                          /* internal state */

  /* Set up the internal state */
  a = b = c = 0xdeadbeef + ((unsigned int)length) + initval;

  const unsigned int *k = (const unsigned int *)key;         /* read 32-bit chunks */

  /*------ all but last block: aligned reads and affect 32 bits of (a,b,c) */
  while (length > 12)
  {
    a += k[0];
    b += k[1];
    c += k[2];
    mix(a,b,c);
    length -= 12;
    k += 3;
  }

  /*----------------------------- handle the last (probably partial) block */
  switch(length)
  {
    case 12: c+=k[2]; b+=k[1]; a+=k[0]; break;
    case 11: c+=k[2]&0xffffff; b+=k[1]; a+=k[0]; break;
    case 10: c+=k[2]&0xffff; b+=k[1]; a+=k[0]; break;
    case 9 : c+=k[2]&0xff; b+=k[1]; a+=k[0]; break;
    case 8 : b+=k[1]; a+=k[0]; break;
    case 7 : b+=k[1]&0xffffff; a+=k[0]; break;
    case 6 : b+=k[1]&0xffff; a+=k[0]; break;
    case 5 : b+=k[1]&0xff; a+=k[0]; break;
    case 4 : a+=k[0]; break;
    case 3 : a+=k[0]&0xffffff; break;
    case 2 : a+=k[0]&0xffff; break;
    case 1 : a+=k[0]&0xff; break;
    case 0 : return c;              /* zero length strings require no mixing */
  }

  final(a,b,c);
  return c;
}

__global__ void jk3_hash_kernel(
    const unsigned int *__restrict__ lengths,
    const unsigned int *__restrict__ initvals,
    const unsigned int *__restrict__ keys,
    unsigned int *__restrict__ out,
    const int N )
{
  int id = blockDim.x*blockIdx.x+threadIdx.x;
  if (id >= N) return;
  unsigned int length = lengths[id];
  const unsigned int initval = initvals[id];
  auto k = (const uint3*) (keys+id*16);  // each key has at most 15 words (60 bytes)

  /* Set up the internal state */
  unsigned int a,b,c;
  a = b = c = 0xdeadbeef + length + initval;

  /*------ all but last block: aligned reads and affect 32 bits of (a,b,c) */
  uint3 v;
  while (length > 12) {
    v = *k++;
    a += v.x;
    b += v.y;
    c += v.z;
    mix(a,b,c);
    length -= 12;
  }
  v = *k;

  /*----------------------------- handle the last (probably partial) block */
  /*
   * "k[2]&0xffffff" actually reads beyond the end of the string, but
   * then masks off the part it's not allowed to read.  Because the
   * string is aligned, the masked-off tail is in the same word as the
   * rest of the string.  Every machine with memory protection I've seen
   * does it on word boundaries, so is OK with this.  But VALGRIND will
   * still catch it and complain.  The masking trick does make the hash
   * noticably faster for short strings (like English words).
   */
  out[id] = mixRemainder(a, b, c, v.x, v.y, v.z, length);
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hb_jenkins_hash", "number of keys (0..60 bytes each, padded to 64)");
  hb::require_block_std("hb_jenkins_hash", a.block);
  hb::require(a.n <= (1L << 26), "hb_jenkins_hash", "n must be <= 2^26 (id*16 fits in int)");
  const int N = (int)a.n;

  // keys: 64-byte random records (upstream copies one 30-char string into every
  // record); lengths rand() % 61 and initvals i % 2 as upstream
  std::vector<unsigned int> keys((size_t)N * 16), lens(N), initvals(N), out(N);
  hb::Rng rng(2);
  for (size_t i = 0; i < keys.size(); i++) keys[i] = rng.u32();
  for (int i = 0; i < N; i++) {
    lens[i] = (unsigned int)rng.below(61);
    initvals[i] = i % 2;
  }

  unsigned int *d_keys, *d_lens, *d_initvals, *d_out;
  CUDA_CHECK(cudaMalloc(&d_keys, sizeof(unsigned int) * keys.size()));
  CUDA_CHECK(cudaMalloc(&d_lens, sizeof(unsigned int) * N));
  CUDA_CHECK(cudaMalloc(&d_initvals, sizeof(unsigned int) * N));
  CUDA_CHECK(cudaMalloc(&d_out, sizeof(unsigned int) * N));
  CUDA_CHECK(cudaMemcpy(d_keys, keys.data(), sizeof(unsigned int) * keys.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_lens, lens.data(), sizeof(unsigned int) * N, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_initvals, initvals.data(), sizeof(unsigned int) * N, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_out, 0, sizeof(unsigned int) * N));

  const long grid = ((long)N + a.block - 1) / a.block;  // as upstream
  auto launch = [&](cudaStream_t s) {
    jk3_hash_kernel<<<grid, a.block, 0, s>>>(d_lens, d_initvals, d_keys, d_out, N);
  };
  // exact reference: upstream's host hashlittle on the same 64-byte records
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(out.data(), d_out, sizeof(unsigned int) * N, cudaMemcpyDeviceToHost));
    for (int i = 0; i < N; i++)
      if (out[i] != hashlittle(&keys[(size_t)i * 16], lens[i], initvals[i])) return false;
    return true;
  };
  int rc = bench::run("hb_jenkins_hash", a, grid, launch, verify);
  cudaFree(d_keys); cudaFree(d_lens); cudaFree(d_initvals); cudaFree(d_out);
  return rc;
}

// keep the short macro names out of anything nvcc appends to this translation unit
#undef rot
#undef mix
#undef final
