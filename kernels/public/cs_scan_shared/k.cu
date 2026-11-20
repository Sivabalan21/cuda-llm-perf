// Batched exclusive prefix sum (uint) of independent 256-element arrays, entirely in shared
// memory: each thread loads one uint4, scans it in registers, and a block-wide naive
// (Hillis-Steele, log2 steps with two barriers each) scan combines the per-thread totals.
// Origin: NVIDIA/cuda-samples cpp/2_Concepts_and_Techniques/scan/scan.cu @ 0ec046d5e99d7214cc8e9fbac2cc1e66f3019878, kernel scanExclusiveShared (BSD-3-Clause)
// Kernel code copied unchanged EXCEPT: THREADBLOCK_SIZE (upstream #define 256, sizes the
// shared array s_Data[2 * THREADBLOCK_SIZE]) is now a template parameter equal to --block.
// Host code is new, following upstream scanExclusiveShort(): arrayLength = 256 (any power of
// two in [4, 4*blockDim] is allowed upstream; 256 is the largest that works for B = 64).
// Build: nvcc -O3 -arch=sm_75 -Xptxas -v -I harness kernels/public/cs_scan_shared/k.cu -o build/kernels/cs_scan_shared
// Run:   build/kernels/cs_scan_shared --n N --block B   (N = total uint elements, multiple of 4096)
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"

namespace cg = cooperative_groups;
typedef unsigned int uint;  // upstream scan_common.h

// ---- begin upstream code (scan.cu lines 36-118; edits marked EDIT) ----
// All three kernels run 512 threads per workgroup
// Must be a power of two
// EDIT: THREADBLOCK_SIZE is a template parameter of scanExclusiveShared (upstream: #define THREADBLOCK_SIZE 256)

////////////////////////////////////////////////////////////////////////////////
// Basic scan codelets
////////////////////////////////////////////////////////////////////////////////
// Naive inclusive scan: O(N * log2(N)) operations
// Allocate 2 * 'size' local memory, initialize the first half
// with 'size' zeros avoiding if(pos >= offset) condition evaluation
// and saving instructions
inline __device__ uint scan1Inclusive(uint idata, volatile uint *s_Data, uint size, cg::thread_block cta)
{
    uint pos    = 2 * threadIdx.x - (threadIdx.x & (size - 1));
    s_Data[pos] = 0;
    pos += size;
    s_Data[pos] = idata;

    for (uint offset = 1; offset < size; offset <<= 1) {
        cg::sync(cta);
        uint t = s_Data[pos] + s_Data[pos - offset];
        cg::sync(cta);
        s_Data[pos] = t;
    }

    return s_Data[pos];
}

inline __device__ uint scan1Exclusive(uint idata, volatile uint *s_Data, uint size, cg::thread_block cta)
{
    return scan1Inclusive(idata, s_Data, size, cta) - idata;
}

inline __device__ uint4 scan4Inclusive(uint4 idata4, volatile uint *s_Data, uint size, cg::thread_block cta)
{
    // Level-0 inclusive scan
    idata4.y += idata4.x;
    idata4.z += idata4.y;
    idata4.w += idata4.z;

    // Level-1 exclusive scan
    uint oval = scan1Exclusive(idata4.w, s_Data, size / 4, cta);

    idata4.x += oval;
    idata4.y += oval;
    idata4.z += oval;
    idata4.w += oval;

    return idata4;
}

// Exclusive vector scan: the array to be scanned is stored
// in local thread memory scope as uint4
inline __device__ uint4 scan4Exclusive(uint4 idata4, volatile uint *s_Data, uint size, cg::thread_block cta)
{
    uint4 odata4 = scan4Inclusive(idata4, s_Data, size, cta);
    odata4.x -= idata4.x;
    odata4.y -= idata4.y;
    odata4.z -= idata4.z;
    odata4.w -= idata4.w;
    return odata4;
}

////////////////////////////////////////////////////////////////////////////////
// Scan kernels
////////////////////////////////////////////////////////////////////////////////
template <uint THREADBLOCK_SIZE>  // EDIT: was a #define
__global__ void scanExclusiveShared(uint4 *d_Dst, uint4 *d_Src, uint size)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    __shared__ uint  s_Data[2 * THREADBLOCK_SIZE];

    uint pos = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data
    uint4 idata4 = d_Src[pos];

    // Calculate exclusive scan
    uint4 odata4 = scan4Exclusive(idata4, s_Data, size, cta);

    // Write back
    d_Dst[pos] = odata4;
}
// ---- end upstream code ----

static const uint ARRAY_LENGTH = 256;  // elements per independent scan (upstream arrayLength)

template <uint TB>
static void launch_scan(long blocks, cudaStream_t s, uint* d_Dst, uint* d_Src) {
  // upstream scanExclusiveShort: <<<(batchSize * arrayLength) / (4 * THREADBLOCK_SIZE), THREADBLOCK_SIZE>>>
  scanExclusiveShared<TB><<<blocks, TB, 0, s>>>((uint4*)d_Dst, (uint4*)d_Src, ARRAY_LENGTH);
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "cs_scan_shared", "total uint elements (multiple of 4096), scanned as independent arrays of 256");
  const int B = a.block;
  if (B != 64 && B != 128 && B != 256 && B != 512 && B != 1024) {
    fprintf(stderr, "cs_scan_shared: --block must be 64, 128, 256, 512 or 1024\n");
    return 2;
  }
  // upstream asserts: every block fully packed with data -> n % (4 * B) == 0
  if (a.n % 4096 != 0 || a.n > (1L << 30)) {
    fprintf(stderr, "cs_scan_shared: n must be a multiple of 4096 and <= 2^30\n");
    return 2;
  }
  const size_t n = (size_t)a.n;
  std::vector<uint> hIn(n), hOut(n);
  srand(2009);  // upstream main.cpp
  for (size_t i = 0; i < n; i++) hIn[i] = rand();

  uint *d_Src, *d_Dst;
  CUDA_CHECK(cudaMalloc(&d_Src, n * sizeof(uint)));
  CUDA_CHECK(cudaMalloc(&d_Dst, n * sizeof(uint)));
  CUDA_CHECK(cudaMemcpy(d_Src, hIn.data(), n * sizeof(uint), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_Dst, 0xff, n * sizeof(uint)));

  const long blocks = (long)(n / (4 * (size_t)B));
  auto launch = [&](cudaStream_t s) {
    switch (B) {
      case 64:   launch_scan<64>(blocks, s, d_Dst, d_Src); break;
      case 128:  launch_scan<128>(blocks, s, d_Dst, d_Src); break;
      case 256:  launch_scan<256>(blocks, s, d_Dst, d_Src); break;
      case 512:  launch_scan<512>(blocks, s, d_Dst, d_Src); break;
      case 1024: launch_scan<1024>(blocks, s, d_Dst, d_Src); break;
    }
  };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(hOut.data(), d_Dst, n * sizeof(uint), cudaMemcpyDeviceToHost));
    // upstream scanExclusiveHost: exclusive scan of each 256-element array; uint arithmetic
    // wraps identically on CPU and GPU, so the check is exact.
    for (size_t base = 0; base < n; base += ARRAY_LENGTH) {
      uint sum = 0;
      for (size_t j = 0; j < ARRAY_LENGTH; j++) {
        if (hOut[base + j] != sum) {
          fprintf(stderr, "element %zu: got %u want %u\n", base + j, hOut[base + j], sum);
          return false;
        }
        sum += hIn[base + j];
      }
    }
    return true;
  };
  char extra[64];
  snprintf(extra, sizeof extra, "\"array_length\": %u", ARRAY_LENGTH);
  int rc = bench::run("cs_scan_shared", a, blocks, launch, verify, extra);
  cudaFree(d_Src); cudaFree(d_Dst);
  return rc;
}
