// Work-efficient (Blelloch) exclusive scan of independent segments of 2*block
// ints, entirely in shared memory, with bank-conflict-avoiding padding
// (OFFSET(n) = n >> 5). Up-sweep + down-sweep = 2*log2(2*block) __syncthreads
// steps with a halving/doubling number of active threads. Grid-stride over segments.
// Origin: HeCBench scan-cuda/main.cu @ 4426c9fbdbb5e54b3776bf04a72774f8da4973b3,
// kernel scan_bcao<int, N> (BSD-3-Clause; Copyright (c) 2020 Argonne National
// Laboratory, 2020- Oak Ridge National Laboratory (Zheming Jin)).
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/public/hb_scan_bcao/k.cu -o build/public/hb_scan_bcao
// Run:   build/public/hb_scan_bcao --n N --block B   (N = total ints, multiple of 2048; segment = 2*B)
#include <vector>

#include "bench_util.cuh"
#include "../common/hecbench_util.h"

// bank conflict aware optimization

#define LOG_MEM_BANKS 5
#define OFFSET(n) ((n) >> LOG_MEM_BANKS)

// N is the number of elements to scan in a thread block
template<typename T, int N>
__global__ void scan_bcao(
  const int64_t nblocks,
        T *__restrict__ g_odata,
  const T *__restrict__ g_idata)
{
  __shared__ T temp[2*N];

  for (int64_t bid = blockIdx.x; bid < nblocks; bid += gridDim.x)
  {
    auto gi = g_idata + bid * N;
    auto go = g_odata + bid * N;

    int thid = threadIdx.x;
    int a = thid;
    int b = a + (N/2);
    int oa = OFFSET(a);
    int ob = OFFSET(b);

    temp[a + oa] = gi[a];
    temp[b + ob] = gi[b];

    int offset = 1;
    for (int d = N >> 1; d > 0; d >>= 1)
    {
      __syncthreads();
      if (thid < d)
      {
        int ai = offset*(2*thid+1)-1;
        int bi = offset*(2*thid+2)-1;
        ai += OFFSET(ai);
        bi += OFFSET(bi);
        temp[bi] += temp[ai];
      }
      offset *= 2;
    }

    if (thid == 0) temp[N-1+OFFSET(N-1)] = 0; // clear the last elem
    for (int d = 1; d < N; d *= 2) // traverse down
    {
      offset >>= 1;
      __syncthreads();
      if (thid < d)
      {
        int ai = offset*(2*thid+1)-1;
        int bi = offset*(2*thid+2)-1;
        ai += OFFSET(ai);
        bi += OFFSET(bi);
        T t = temp[ai];
        temp[ai] = temp[bi];
        temp[bi] += t;
      }
    }
    __syncthreads(); // required

    go[a] = temp[a + oa];
    go[b] = temp[b + ob];
  }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hb_scan_bcao", "total number of ints (multiple of 2048)");
  hb::require_block_std("hb_scan_bcao", a.block);
  hb::require(a.n % 2048 == 0, "hb_scan_bcao", "n must be a multiple of 2048");
  const int64_t n = a.n;
  const int seg = 2 * a.block;            // upstream template N = elements per block = 2 * threads
  const int64_t num_blocks = n / seg;
  const size_t bytes = (size_t)n * sizeof(int);

  std::vector<int> h_in(n), h_out(n);
  hb::Rng rng(123);
  for (int64_t i = 0; i < n; i++) h_in[i] = (int)(rng.u32() % 5) + 1;  // as upstream: rand() % 5 + 1

  int *d_in, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_out, 0xff, bytes));

  int dev = 0, sms = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  const long grid = 16L * sms;  // as upstream: 16 * multiProcessorCount, grid-stride over segments
  auto launch = [&](cudaStream_t s) {
    switch (a.block) {
      case 64: scan_bcao<int, 128><<<grid, 64, 0, s>>>(num_blocks, d_out, d_in); break;
      case 128: scan_bcao<int, 256><<<grid, 128, 0, s>>>(num_blocks, d_out, d_in); break;
      case 256: scan_bcao<int, 512><<<grid, 256, 0, s>>>(num_blocks, d_out, d_in); break;
      case 512: scan_bcao<int, 1024><<<grid, 512, 0, s>>>(num_blocks, d_out, d_in); break;
      case 1024: scan_bcao<int, 2048><<<grid, 1024, 0, s>>>(num_blocks, d_out, d_in); break;
    }
  };
  // exact reference: exclusive scan restarted at every segment of 2*block elements
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
    for (int64_t b = 0; b < num_blocks; b++) {
      int acc = 0;
      for (int i = 0; i < seg; i++) {
        int64_t k = b * seg + i;
        if (h_out[k] != acc) return false;
        acc += h_in[k];
      }
    }
    return true;
  };
  char extra[64];
  snprintf(extra, sizeof extra, "\"segment\": %d, \"segments\": %lld", seg, (long long)num_blocks);
  int rc = bench::run("hb_scan_bcao", a, grid, launch, verify, extra);
  cudaFree(d_in); cudaFree(d_out);
  return rc;
}
