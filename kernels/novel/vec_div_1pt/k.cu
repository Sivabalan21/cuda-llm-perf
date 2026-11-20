// Variant of vec_div: one element per thread (grid = ceil(n/block)), no grid-stride loop.
// Origin: own variant of kernels/own_coursework/vectors.cu vecGPU.
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/novel/vec_div_1pt/k.cu -o build/novel/vec_div_1pt
// Run:   build/novel/vec_div_1pt --n N --block B   (N = elements per vector)
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"

#define RANGE 20.0f

__global__ void vecGPU_1pt(const float *ad, const float *bd, float *cd, int n){
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n)
		cd[i] = ad[i] / bd[i];
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "vec_div_1pt", "number of elements in each vector");
  int n = (int)a.n;
  std::vector<float> ha(n), hb(n), hc(n);
  srand(12345);  // fixed seed: same inputs every run
  for (int i = 0; i < n; i++) {
    ha[i] = ((float)rand() / (float)RAND_MAX) * RANGE + 1.0f;  // [1, 21], as in the assignment
    hb[i] = ((float)rand() / (float)RAND_MAX) * RANGE + 1.0f;
  }
  float *ad, *bd, *cd;
  size_t size = (size_t)n * sizeof(float);
  CUDA_CHECK(cudaMalloc(&ad, size));
  CUDA_CHECK(cudaMalloc(&bd, size));
  CUDA_CHECK(cudaMalloc(&cd, size));
  CUDA_CHECK(cudaMemcpy(ad, ha.data(), size, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(bd, hb.data(), size, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(cd, 0, size));

  const int threads = a.block;
  const long blocks = ((long)n + threads - 1) / threads;
  auto launch = [&](cudaStream_t s) { vecGPU_1pt<<<blocks, threads, 0, s>>>(ad, bd, cd, n); };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(hc.data(), cd, size, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++)
      if (!(hc[i] == ha[i] / hb[i])) return false;
    return true;
  };
  int rc = bench::run("vec_div_1pt", a, blocks, launch, verify);
  cudaFree(ad); cudaFree(bd); cudaFree(cd);
  return rc;
}
