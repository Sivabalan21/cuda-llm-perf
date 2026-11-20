// One radix-4 butterfly pass of the Fast Walsh(-Hadamard) Transform in global memory:
// each thread loads 4 floats at distance 'stride' (= n/4, the first pass of upstream
// fwtBatchGPU for one vector of length n), combines them and stores 4 floats.
// Origin: NVIDIA/cuda-samples cpp/5_Domain_Specific/fastWalshTransform/fastWalshTransform_kernel.cuh @ 0ec046d5e99d7214cc8e9fbac2cc1e66f3019878, kernel fwtBatch2Kernel (BSD-3-Clause)
// Kernel code copied unchanged. Host code is new. Upstream runs the pass in place
// (d_Output == d_Input); here input and output are different buffers so that repeated
// launches give identical results (same loads and stores per launch).
// Build: nvcc -O3 -arch=sm_75 -Xptxas -v -I harness kernels/public/cs_fwt_radix4/k.cu -o build/kernels/cs_fwt_radix4
// Run:   build/kernels/cs_fwt_radix4 --n N --block B   (N = vector length, power of two >= 4096)
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"

// ---- begin upstream code (fastWalshTransform_kernel.cuh lines 111-148) ----

////////////////////////////////////////////////////////////////////////////////
// Single in-global memory radix-4 Fast Walsh Transform pass
// (for strides exceeding elementary vector size)
////////////////////////////////////////////////////////////////////////////////
__global__ void fwtBatch2Kernel(float *d_Output, float *d_Input, int stride)
{
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    const int N   = blockDim.x * gridDim.x * 4;

    float *d_Src = d_Input + blockIdx.y * N;
    float *d_Dst = d_Output + blockIdx.y * N;

    int lo = pos & (stride - 1);
    int i0 = ((pos - lo) << 2) + lo;
    int i1 = i0 + stride;
    int i2 = i1 + stride;
    int i3 = i2 + stride;

    float D0 = d_Src[i0];
    float D1 = d_Src[i1];
    float D2 = d_Src[i2];
    float D3 = d_Src[i3];

    float T;
    T         = D0;
    D0        = D0 + D2;
    D2        = T - D2;
    T         = D1;
    D1        = D1 + D3;
    D3        = T - D3;
    T         = D0;
    d_Dst[i0] = D0 + D1;
    d_Dst[i1] = T - D1;
    T         = D2;
    d_Dst[i2] = D2 + D3;
    d_Dst[i3] = T - D3;
}
// ---- end upstream code ----

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "cs_fwt_radix4", "vector length (power of two, 4096 .. 2^29)");
  const long n = a.n;
  // the kernel derives N = blockDim.x * gridDim.x * 4, so n must be a multiple of 4*B: use powers of two
  if ((n & (n - 1)) != 0 || n < 4096 || n > (1L << 29)) {
    fprintf(stderr, "cs_fwt_radix4: n must be a power of two in [4096, 2^29]\n");
    return 2;
  }
  const int threads = a.block;
  if ((threads & (threads - 1)) != 0 || threads < 32) {
    fprintf(stderr, "cs_fwt_radix4: --block must be a power of two >= 32\n");
    return 2;
  }
  const int stride = (int)(n / 4);  // first radix-4 pass of upstream fwtBatchGPU: N / 4
  std::vector<float> hIn(n), hOut(n);
  srand(12345);
  for (long i = 0; i < n; i++) hIn[i] = (float)(rand() % 1024 - 512);  // integers: exact sums

  float *d_In, *d_Out;
  CUDA_CHECK(cudaMalloc(&d_In, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Out, n * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_In, hIn.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_Out, 0xff, n * sizeof(float)));  // NaN until written

  const dim3 grid((unsigned int)(n / (4L * threads)), 1);  // upstream: grid(N / (4 * THREAD_N), M), M = 1 vector
  auto launch = [&](cudaStream_t s) { fwtBatch2Kernel<<<grid, threads, 0, s>>>(d_Out, d_In, stride); };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(hOut.data(), d_Out, n * sizeof(float), cudaMemcpyDeviceToHost));
    // Same butterfly on the CPU. Inputs are integers in [-512, 511], so all sums are exact.
    for (long pos = 0; pos < n / 4; pos++) {
      long lo = pos & (stride - 1);
      long i0 = ((pos - lo) << 2) + lo, i1 = i0 + stride, i2 = i1 + stride, i3 = i2 + stride;
      float D0 = hIn[i0], D1 = hIn[i1], D2 = hIn[i2], D3 = hIn[i3];
      float want[4] = {(D0 + D2) + (D1 + D3), (D0 + D2) - (D1 + D3), (D0 - D2) + (D1 - D3), (D0 - D2) - (D1 - D3)};
      long idx[4] = {i0, i1, i2, i3};
      for (int k = 0; k < 4; k++)
        if (hOut[idx[k]] != want[k]) {
          fprintf(stderr, "element %ld: got %g want %g\n", idx[k], hOut[idx[k]], want[k]);
          return false;
        }
    }
    return true;
  };
  char extra[64];
  snprintf(extra, sizeof extra, "\"stride\": %d", stride);
  int rc = bench::run("cs_fwt_radix4", a, (long)grid.x, launch, verify, extra);
  cudaFree(d_In); cudaFree(d_Out);
  return rc;
}
