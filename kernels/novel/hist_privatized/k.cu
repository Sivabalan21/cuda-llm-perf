// 256-bin histogram of N bytes (unsigned char, values 0..255) with a private
// per-block histogram in shared memory: shared-memory atomicAdd per element,
// then one global atomicAdd per non-empty bin per block.
// Grid = one full wave of resident blocks (SMs x max active blocks per SM from
// the occupancy API, capped at ceil(N/B)); a grid-stride loop covers the input,
// so the number of global atomics is at most 256 * grid, independent of N.
// Origin: new kernel written for this project.
// The 256 bins are zeroed with cudaMemsetAsync inside the timed launch (1 KB,
// negligible) so every launch produces the same histogram.
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/novel/hist_privatized/k.cu -o build/novel/hist_privatized
// Run:   build/novel/hist_privatized --n N --block B   (N = number of input bytes)
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"

#define NBINS 256

__global__ void hist_privatized(const unsigned char* __restrict__ data, size_t n,
                                unsigned int* __restrict__ bins)
{
    __shared__ unsigned int local[NBINS];
    for (int b = threadIdx.x; b < NBINS; b += blockDim.x) local[b] = 0;
    __syncthreads();

    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        atomicAdd(&local[data[i]], 1u);
    __syncthreads();

    for (int b = threadIdx.x; b < NBINS; b += blockDim.x) {
        const unsigned int c = local[b];
        if (c) atomicAdd(&bins[b], c);
    }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hist_privatized", "number of input bytes (values 0..255)");
  if (a.n > 2147483647L) { fprintf(stderr, "hist_privatized: N must be < 2^31\n"); return 2; }
  const size_t n = (size_t)a.n;

  std::vector<unsigned char> h_data(n);
  unsigned int seed = 12345u;  // fixed LCG seed: uniform bytes, same every run
  for (size_t i = 0; i < n; i++) {
    seed = seed * 1664525u + 1013904223u;
    h_data[i] = (unsigned char)(seed >> 24);
  }
  std::vector<unsigned int> want(NBINS, 0), got(NBINS);
  for (size_t i = 0; i < n; i++) want[h_data[i]]++;

  unsigned char* d_data;
  unsigned int* d_bins;
  CUDA_CHECK(cudaMalloc(&d_data, n));
  CUDA_CHECK(cudaMalloc(&d_bins, NBINS * sizeof(unsigned int)));
  CUDA_CHECK(cudaMemcpy(d_data, h_data.data(), n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_bins, 0xff, NBINS * sizeof(unsigned int)));

  const int threads = a.block;
  int dev = 0, sms = 0, per_sm = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, hist_privatized, threads, 0));
  if (per_sm < 1) per_sm = 1;
  const long need = (long)((n + threads - 1) / threads);
  const long blocks = std::max(1L, std::min((long)sms * per_sm, need));

  auto launch = [&](cudaStream_t s) {
    CUDA_CHECK(cudaMemsetAsync(d_bins, 0, NBINS * sizeof(unsigned int), s));
    hist_privatized<<<blocks, threads, 0, s>>>(d_data, n, d_bins);
  };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(got.data(), d_bins, NBINS * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    return got == want;
  };
  char extra[64];
  snprintf(extra, sizeof extra, "\"blocks_per_sm\": %d, \"sms\": %d", per_sm, sms);
  int rc = bench::run("hist_privatized", a, blocks, launch, verify, extra);
  cudaFree(d_data); cudaFree(d_bins);
  return rc;
}
