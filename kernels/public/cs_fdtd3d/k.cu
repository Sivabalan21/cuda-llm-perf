// 3D 25-point star stencil (radius 4, symmetric coefficients in __constant__ memory) on an
// N x N x N float volume with a 4-cell halo: one thread per (x, y) column marches along z,
// keeping the z-neighbours in registers and staging each xy-plane (+ halo) in shared memory.
// One time step (one launch) is timed.
// Origin: NVIDIA/cuda-samples cpp/5_Domain_Specific/FDTD3d/inc/FDTD3dGPUKernel.cuh @ 0ec046d5e99d7214cc8e9fbac2cc1e66f3019878, kernel FiniteDifferencesKernel (BSD-3-Clause)
// Kernel code copied unchanged (the line break between "__global__ void" and the kernel name
// is joined; whitespace only). k_blockDimX / k_blockDimMaxY from inc/FDTD3dGPU.h. Host code is
// new, following src/FDTD3dGPU.cu (block 32 x B/32, 128-byte padding offset, coefficients 0.1).
// Build: nvcc -O3 -arch=sm_75 -Xptxas -v -I harness kernels/public/cs_fdtd3d/k.cu -o build/kernels/cs_fdtd3d
// Run:   build/kernels/cs_fdtd3d --n N --block B   (N = inner volume edge, multiple of 32; volume N^3)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"

// ---- begin upstream code (inc/FDTD3dGPU.h lines 39-40) ----
#define k_blockDimX    32
#define k_blockDimMaxY 16
// ---- end upstream code ----

// ---- begin upstream code (FDTD3dGPUKernel.cuh lines 28-160, without line 30 '#include "FDTD3dGPU.h"') ----
#include <cooperative_groups.h>


namespace cg = cooperative_groups;

// Note: If you change the RADIUS, you should also change the unrolling below
#define RADIUS 4

__constant__ float stencil[RADIUS + 1];

__global__ void FiniteDifferencesKernel(float *output, const float *input, const int dimx, const int dimy, const int dimz)
{
    bool      validr = true;
    bool      validw = true;
    const int gtidx  = blockIdx.x * blockDim.x + threadIdx.x;
    const int gtidy  = blockIdx.y * blockDim.y + threadIdx.y;
    const int ltidx  = threadIdx.x;
    const int ltidy  = threadIdx.y;
    const int workx  = blockDim.x;
    const int worky  = blockDim.y;
    // Handle to thread block group
    cg::thread_block cta = cg::this_thread_block();
    __shared__ float tile[k_blockDimMaxY + 2 * RADIUS][k_blockDimX + 2 * RADIUS];

    const int stride_y = dimx + 2 * RADIUS;
    const int stride_z = stride_y * (dimy + 2 * RADIUS);

    int inputIndex  = 0;
    int outputIndex = 0;

    // Advance inputIndex to start of inner volume
    inputIndex += RADIUS * stride_y + RADIUS;

    // Advance inputIndex to target element
    inputIndex += gtidy * stride_y + gtidx;

    float infront[RADIUS];
    float behind[RADIUS];
    float current;

    const int tx = ltidx + RADIUS;
    const int ty = ltidy + RADIUS;

    // Check in bounds
    if ((gtidx >= dimx + RADIUS) || (gtidy >= dimy + RADIUS))
        validr = false;

    if ((gtidx >= dimx) || (gtidy >= dimy))
        validw = false;

    // Preload the "infront" and "behind" data
    for (int i = RADIUS - 2; i >= 0; i--) {
        if (validr)
            behind[i] = input[inputIndex];

        inputIndex += stride_z;
    }

    if (validr)
        current = input[inputIndex];

    outputIndex = inputIndex;
    inputIndex += stride_z;

    for (int i = 0; i < RADIUS; i++) {
        if (validr)
            infront[i] = input[inputIndex];

        inputIndex += stride_z;
    }

// Step through the xy-planes
#pragma unroll 9

    for (int iz = 0; iz < dimz; iz++) {
        // Advance the slice (move the thread-front)
        for (int i = RADIUS - 1; i > 0; i--)
            behind[i] = behind[i - 1];

        behind[0] = current;
        current   = infront[0];
#pragma unroll 4

        for (int i = 0; i < RADIUS - 1; i++)
            infront[i] = infront[i + 1];

        if (validr)
            infront[RADIUS - 1] = input[inputIndex];

        inputIndex += stride_z;
        outputIndex += stride_z;
        cg::sync(cta);

        // Note that for the work items on the boundary of the problem, the
        // supplied index when reading the halo (below) may wrap to the
        // previous/next row or even the previous/next xy-plane. This is
        // acceptable since a) we disable the output write for these work
        // items and b) there is at least one xy-plane before/after the
        // current plane, so the access will be within bounds.

        // Update the data slice in the local tile
        // Halo above & below
        if (ltidy < RADIUS) {
            tile[ltidy][tx]                  = input[outputIndex - RADIUS * stride_y];
            tile[ltidy + worky + RADIUS][tx] = input[outputIndex + worky * stride_y];
        }

        // Halo left & right
        if (ltidx < RADIUS) {
            tile[ty][ltidx]                  = input[outputIndex - RADIUS];
            tile[ty][ltidx + workx + RADIUS] = input[outputIndex + workx];
        }

        tile[ty][tx] = current;
        cg::sync(cta);

        // Compute the output value
        float value = stencil[0] * current;
#pragma unroll 4

        for (int i = 1; i <= RADIUS; i++) {
            value += stencil[i]
                   * (infront[i - 1] + behind[i - 1] + tile[ty - i][tx] + tile[ty + i][tx] + tile[ty][tx - i]
                      + tile[ty][tx + i]);
        }

        // Store the output value
        if (validw)
            output[outputIndex] = value;
    }
}
// ---- end upstream code ----

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "cs_fdtd3d", "inner volume edge (multiple of 32); volume N^3 + 4-cell halo");
  // upstream fdtdGPU: dimBlock = (k_blockDimX, min(B / k_blockDimX, k_blockDimMaxY)) and
  // dimBlock.y must be >= RADIUS; the shared tile holds at most k_blockDimMaxY rows.
  // So B = 128, 256, 512 (32x4, 32x8, 32x16) are the valid sizes.
  const int by = a.block / k_blockDimX;
  if (a.block % k_blockDimX != 0 || by < RADIUS || by > k_blockDimMaxY) {
    fprintf(stderr, "cs_fdtd3d: --block must be 128, 256 or 512\n");
    return 2;
  }
  if (a.n % 32 != 0 || a.n > 1024) {  // int indexing inside the kernel: (n+8)^3 < 2^31
    fprintf(stderr, "cs_fdtd3d: n must be a multiple of 32 and <= 1024\n");
    return 2;
  }
  const int dimx = (int)a.n, dimy = (int)a.n, dimz = (int)a.n;
  const int ox = dimx + 2 * RADIUS, oy = dimy + 2 * RADIUS, oz = dimz + 2 * RADIUS;
  const size_t volumeSize = (size_t)ox * oy * oz;
  const int padding = (128 / sizeof(float)) - RADIUS;  // upstream: inner data starts on a 128 B boundary
  const size_t paddedVolumeSize = volumeSize + padding;

  std::vector<float> hIn(volumeSize), hOut(volumeSize);
  srand(0);  // upstream generateRandomData: uniform in [0, 1]
  for (size_t i = 0; i < volumeSize; i++) hIn[i] = (float)rand() / (float)RAND_MAX;
  float coeff[RADIUS + 1];
  for (int i = 0; i <= RADIUS; i++) coeff[i] = 0.1f;  // upstream FDTD3d.cpp

  float *bufferIn, *bufferOut;
  CUDA_CHECK(cudaMalloc(&bufferIn, paddedVolumeSize * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&bufferOut, paddedVolumeSize * sizeof(float)));
  CUDA_CHECK(cudaMemset(bufferIn, 0, paddedVolumeSize * sizeof(float)));
  CUDA_CHECK(cudaMemset(bufferOut, 0xff, paddedVolumeSize * sizeof(float)));  // inner volume NaN until written
  CUDA_CHECK(cudaMemcpy(bufferIn + padding, hIn.data(), volumeSize * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpyToSymbol(stencil, coeff, (RADIUS + 1) * sizeof(float)));
  float* bufferSrc = bufferIn + padding;
  float* bufferDst = bufferOut + padding;

  const dim3 dimBlock(k_blockDimX, by);
  const dim3 dimGrid((dimx + dimBlock.x - 1) / dimBlock.x, (dimy + dimBlock.y - 1) / dimBlock.y);
  auto launch = [&](cudaStream_t s) {
    FiniteDifferencesKernel<<<dimGrid, dimBlock, 0, s>>>(bufferDst, bufferSrc, dimx, dimy, dimz);
  };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(hOut.data(), bufferDst, volumeSize * sizeof(float), cudaMemcpyDeviceToHost));
    // Inner points only (the kernel never writes the halo). All inputs and coefficients are
    // positive, so the 25-term float sum has relative error <~ 25 * 2^-24; allow 1e-5.
    const size_t sy = ox, sz = (size_t)ox * oy;
    for (int z = 0; z < dimz; z++)
      for (int y = 0; y < dimy; y++)
        for (int x = 0; x < dimx; x++) {
          const size_t c = (size_t)(z + RADIUS) * sz + (size_t)(y + RADIUS) * sy + (x + RADIUS);
          double want = (double)coeff[0] * hIn[c];
          for (int i = 1; i <= RADIUS; i++)
            want += (double)coeff[i] * ((double)hIn[c + i * sz] + hIn[c - i * sz] + hIn[c + i * sy] +
                                        hIn[c - i * sy] + hIn[c + i] + hIn[c - i]);
          if (!bench::close_rel(hOut[c], want, 1e-5, 1e-6)) {
            fprintf(stderr, "(%d,%d,%d): got %.7g want %.7g\n", x, y, z, hOut[c], want);
            return false;
          }
        }
    return true;
  };
  char extra[96];
  snprintf(extra, sizeof extra, "\"block_x\": %u, \"block_y\": %u, \"grid_x\": %u, \"grid_y\": %u", dimBlock.x,
           dimBlock.y, dimGrid.x, dimGrid.y);
  int rc = bench::run("cs_fdtd3d", a, (long)dimGrid.x * dimGrid.y, launch, verify, extra);
  cudaFree(bufferIn); cudaFree(bufferOut);
  return rc;
}
