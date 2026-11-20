// ROW pass of a separable 2D convolution (radius 8, 17 taps in __constant__ memory) on an N x N float image.
// Each block (16 x Y threads) stages a 16*8-pixel-wide row strip plus a 16-pixel halo on each
// side in shared memory, then every thread computes 8 outputs.
// Origin: NVIDIA/cuda-samples cpp/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu @ 0ec046d5e99d7214cc8e9fbac2cc1e66f3019878, kernel convolutionRowsKernel (BSD-3-Clause)
// Kernel code copied unchanged EXCEPT: the block height ROWS_BLOCKDIM_Y (upstream #define) is now a
// template parameter so that --block can vary it (block = 16 x (B/16)); everything else in
// the kernel is verbatim. KERNEL_RADIUS/KERNEL_LENGTH from convolutionSeparable_common.h.
// Host code is new; inputs as in upstream main.cpp (integers 0..15 for image and taps).
// Build: nvcc -O3 -arch=sm_75 -Xptxas -v -I harness kernels/public/cs_conv_rows/k.cu -o build/kernels/cs_conv_rows
// Run:   build/kernels/cs_conv_rows --n N --block B   (N = image width = height)
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"

namespace cg = cooperative_groups;

// ---- begin upstream code (convolutionSeparable_common.h lines 31-32) ----
#define KERNEL_RADIUS 8
#define KERNEL_LENGTH (2 * KERNEL_RADIUS + 1)
// ---- end upstream code ----

// ---- begin upstream code (convolutionSeparable.cu line 38 and lines 48-104; edits marked EDIT) ----
__constant__ float c_Kernel[KERNEL_LENGTH];

#define ROWS_BLOCKDIM_X   16
// EDIT: ROWS_BLOCKDIM_Y is a template parameter of the kernel (upstream: #define ROWS_BLOCKDIM_Y 4)
#define ROWS_RESULT_STEPS 8
#define ROWS_HALO_STEPS   1

template <int ROWS_BLOCKDIM_Y>  // EDIT: was a #define
__global__ void convolutionRowsKernel(float *d_Dst, float *d_Src, int imageW, int imageH, int pitch)
{
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    __shared__ float s_Data[ROWS_BLOCKDIM_Y][(ROWS_RESULT_STEPS + 2 * ROWS_HALO_STEPS) * ROWS_BLOCKDIM_X];

    // Offset to the left halo edge
    const int baseX = (blockIdx.x * ROWS_RESULT_STEPS - ROWS_HALO_STEPS) * ROWS_BLOCKDIM_X + threadIdx.x;
    const int baseY = blockIdx.y * ROWS_BLOCKDIM_Y + threadIdx.y;

    d_Src += baseY * pitch + baseX;
    d_Dst += baseY * pitch + baseX;

// Load main data
#pragma unroll

    for (int i = ROWS_HALO_STEPS; i < ROWS_HALO_STEPS + ROWS_RESULT_STEPS; i++) {
        s_Data[threadIdx.y][threadIdx.x + i * ROWS_BLOCKDIM_X] = d_Src[i * ROWS_BLOCKDIM_X];
    }

// Load left halo
#pragma unroll

    for (int i = 0; i < ROWS_HALO_STEPS; i++) {
        s_Data[threadIdx.y][threadIdx.x + i * ROWS_BLOCKDIM_X] =
            (baseX >= -i * ROWS_BLOCKDIM_X) ? d_Src[i * ROWS_BLOCKDIM_X] : 0;
    }

// Load right halo
#pragma unroll

    for (int i = ROWS_HALO_STEPS + ROWS_RESULT_STEPS; i < ROWS_HALO_STEPS + ROWS_RESULT_STEPS + ROWS_HALO_STEPS; i++) {
        s_Data[threadIdx.y][threadIdx.x + i * ROWS_BLOCKDIM_X] =
            (imageW - baseX > i * ROWS_BLOCKDIM_X) ? d_Src[i * ROWS_BLOCKDIM_X] : 0;
    }

    // Compute and store results
    cg::sync(cta);
#pragma unroll

    for (int i = ROWS_HALO_STEPS; i < ROWS_HALO_STEPS + ROWS_RESULT_STEPS; i++) {
        float sum = 0;

#pragma unroll

        for (int j = -KERNEL_RADIUS; j <= KERNEL_RADIUS; j++) {
            sum += c_Kernel[KERNEL_RADIUS - j] * s_Data[threadIdx.y][threadIdx.x + i * ROWS_BLOCKDIM_X + j];
        }

        d_Dst[i * ROWS_BLOCKDIM_X] = sum;
    }
}
// ---- end upstream code ----

template <int Y>
static void launch_rows(dim3 grid, cudaStream_t s, float* d_Dst, float* d_Src, int W, int H) {
  convolutionRowsKernel<Y><<<grid, dim3(ROWS_BLOCKDIM_X, Y), 0, s>>>(d_Dst, d_Src, W, H, W);
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "cs_conv_rows", "image width = height (multiple of 128)");
  // block = 16 x Y with Y = B/16; upstream asserts imageW % (8*16) == 0 and imageH % Y == 0
  const int Y = a.block / ROWS_BLOCKDIM_X;
  if (a.block % ROWS_BLOCKDIM_X != 0 || (Y != 4 && Y != 8 && Y != 16 && Y != 32 && Y != 64)) {
    fprintf(stderr, "cs_conv_rows: --block must be 64, 128, 256, 512 or 1024\n");
    return 2;
  }
  if (a.n % (ROWS_RESULT_STEPS * ROWS_BLOCKDIM_X) != 0 || a.n % 64 != 0 || a.n > 32768) {
    fprintf(stderr, "cs_conv_rows: n must be a multiple of 128 and <= 32768\n");
    return 2;
  }
  const int W = (int)a.n, H = (int)a.n;
  const size_t npix = (size_t)W * H;
  std::vector<float> hK(KERNEL_LENGTH), hIn(npix), hOut(npix);
  srand(200);  // upstream main.cpp
  for (int i = 0; i < KERNEL_LENGTH; i++) hK[i] = (float)(rand() % 16);
  for (size_t i = 0; i < npix; i++) hIn[i] = (float)(rand() % 16);

  float *d_In, *d_Out;
  CUDA_CHECK(cudaMalloc(&d_In, npix * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Out, npix * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_In, hIn.data(), npix * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_Out, 0xff, npix * sizeof(float)));  // NaN until written
  CUDA_CHECK(cudaMemcpyToSymbol(c_Kernel, hK.data(), KERNEL_LENGTH * sizeof(float)));

  const dim3 grid(W / (ROWS_RESULT_STEPS * ROWS_BLOCKDIM_X), H / Y);  // upstream convolutionRowsGPU
  auto launch = [&](cudaStream_t s) {
    switch (Y) {
      case 4:  launch_rows<4>(grid, s, d_Out, d_In, W, H); break;
      case 8:  launch_rows<8>(grid, s, d_Out, d_In, W, H); break;
      case 16: launch_rows<16>(grid, s, d_Out, d_In, W, H); break;
      case 32: launch_rows<32>(grid, s, d_Out, d_In, W, H); break;
      case 64: launch_rows<64>(grid, s, d_Out, d_In, W, H); break;
    }
  };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(hOut.data(), d_Out, npix * sizeof(float), cudaMemcpyDeviceToHost));
    // upstream convolutionRowCPU (zero padding). Image and taps are integers 0..15, so every
    // partial sum is an integer < 2^24 and the GPU result must match EXACTLY.
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++) {
        float sum = 0;
        for (int k = -KERNEL_RADIUS; k <= KERNEL_RADIUS; k++) {
          int d = x + k;
          if (d >= 0 && d < W) sum += hIn[(size_t)y * W + d] * hK[KERNEL_RADIUS - k];
        }
        if (hOut[(size_t)y * W + x] != sum) {
          fprintf(stderr, "(%d,%d): got %g want %g\n", x, y, hOut[(size_t)y * W + x], sum);
          return false;
        }
      }
    return true;
  };
  char extra[96];
  snprintf(extra, sizeof extra, "\"block_x\": %d, \"block_y\": %d, \"grid_x\": %u, \"grid_y\": %u",
           ROWS_BLOCKDIM_X, Y, grid.x, grid.y);
  int rc = bench::run("cs_conv_rows", a, (long)grid.x * grid.y, launch, verify, extra);
  cudaFree(d_In); cudaFree(d_Out);
  return rc;
}
