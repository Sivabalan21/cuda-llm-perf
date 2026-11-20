// 256-bin histogram of N bytes (unsigned char, values 0..255), one thread per
// input byte, one global atomicAdd per element straight into the 256 bins.
// All atomics land on 256 addresses (1 KB) -> heavy same-address contention in L2.
// Origin: new kernel written for this project.
// The 256 bins are zeroed with cudaMemsetAsync inside the timed launch (1 KB,
// negligible) so every launch produces the same histogram.
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/novel/hist_atomic/k.cu -o build/novel/hist_atomic
// Run:   build/novel/hist_atomic --n N --block B   (N = number of input bytes)
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"

#define NBINS 256

__global__ void hist_atomic(const unsigned char* __restrict__ data, size_t n,
                            unsigned int* __restrict__ bins)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&bins[data[i]], 1u);
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hist_atomic", "number of input bytes (values 0..255)");
  if (a.n > 2147483647L) { fprintf(stderr, "hist_atomic: N must be < 2^31\n"); return 2; }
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
  const long blocks = (long)((n + threads - 1) / threads);
  auto launch = [&](cudaStream_t s) {
    CUDA_CHECK(cudaMemsetAsync(d_bins, 0, NBINS * sizeof(unsigned int), s));
    hist_atomic<<<blocks, threads, 0, s>>>(d_data, n, d_bins);
  };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(got.data(), d_bins, NBINS * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    return got == want;
  };
  int rc = bench::run("hist_atomic", a, blocks, launch, verify);
  cudaFree(d_data); cudaFree(d_bins);
  return rc;
}
