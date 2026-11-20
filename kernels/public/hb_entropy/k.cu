// Local Shannon entropy of a 4-bit image in a 5x5 window: per pixel, a
// 16-bin histogram of the 25 neighbours is built in a per-thread column of
// shared memory (sd_count[value][thread], indexed by DATA -> bank conflicts),
// then entropy = log2(total) - sum(logTable[count]) / total.
// Origin: HeCBench entropy-cuda/main.cu @ 4426c9fbdbb5e54b3776bf04a72774f8da4973b3,
// kernel entropy_opt<bsize_x, bsize_y> (MIT licence, see below).
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/public/hb_entropy/k.cu -o build/public/hb_entropy
// Run:   build/public/hb_entropy --n N --block B   (N = image side; B in {64,128,256,512} -> 8x8,16x8,16x16,32x16)
//
// ---- licence of the kernel code (HeCBench entropy-cuda/LICENSE) ----
// The MIT License (MIT)
//
// Copyright (c) 2013-2020 Michael Rose and contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include <cmath>
#include <vector>

#include "bench_util.cuh"
#include "../common/hecbench_util.h"

template<int bsize_x, int bsize_y>
__global__ void entropy_opt(
       float *__restrict__ d_entropy,
  const  char*__restrict__ d_val,
  const float*__restrict__ d_logTable,
  int height, int width)
{
  __shared__ int sd_count[16][bsize_y*bsize_x];

  const int x = threadIdx.x + blockIdx.x * blockDim.x;
  const int y = threadIdx.y + blockIdx.y * blockDim.y;
  if (y >= height || x >= width) return;

  const int idx = threadIdx.y*bsize_x + threadIdx.x;

  for(int i = 0; i < 16;i++) sd_count[i][idx] = 0;

  char total = 0;
  for(int dy = -2; dy <= 2; dy++) {
    for(int dx = -2; dx <= 2; dx++) {
      int xx = x + dx,
          yy = y + dy;

      if(xx >= 0 && yy >= 0 && yy < height && xx < width) {
        sd_count[d_val[yy*width+xx]][idx]++;
        total++;
      }
    }
  }

  float entropy = 0;
  for(int k = 0; k < 16; k++)
    entropy -= d_logTable[sd_count[k][idx]];

  entropy = entropy / total + __log2f(total);
  d_entropy[y*width+x] = entropy;
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hb_entropy", "image side N (N x N 4-bit pixels)");
  static const int valid[] = {64, 128, 256, 512};  // 1024 threads would need 64 KB of shared memory
  hb::require_block("hb_entropy", a.block, valid, 4);
  hb::require(a.n <= 46340, "hb_entropy", "n must be <= 46340 (n*n fits in int)");
  const int width = (int)a.n, height = (int)a.n;
  const size_t pix = (size_t)width * height;

  std::vector<char> input(pix);
  std::vector<float> output(pix);
  hb::Rng rng(123);
  for (size_t i = 0; i < pix; i++) input[i] = (char)(rng.u32() % 16);  // as upstream: rand() % 16

  float logTable[26];  // as upstream
  for (int i = 0; i <= 25; i++) logTable[i] = i <= 1 ? 0 : i*log2f(i);

  char* d_input;
  float *d_output, *d_logTable;
  CUDA_CHECK(cudaMalloc(&d_input, pix));
  CUDA_CHECK(cudaMalloc(&d_output, pix * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_logTable, sizeof(logTable)));
  CUDA_CHECK(cudaMemcpy(d_input, input.data(), pix, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_logTable, logTable, sizeof(logTable), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_output, 0xff, pix * sizeof(float)));

  const dim3 blk = hb::block2d(a.block);
  const dim3 grid2((width + blk.x - 1) / blk.x, (height + blk.y - 1) / blk.y);  // as upstream (16x16)
  const long grid = (long)grid2.x * grid2.y;
  auto launch = [&](cudaStream_t s) {
    switch (a.block) {
      case 64: entropy_opt<8, 8><<<grid2, blk, 0, s>>>(d_output, d_input, d_logTable, height, width); break;
      case 128: entropy_opt<16, 8><<<grid2, blk, 0, s>>>(d_output, d_input, d_logTable, height, width); break;
      case 256: entropy_opt<16, 16><<<grid2, blk, 0, s>>>(d_output, d_input, d_logTable, height, width); break;
      case 512: entropy_opt<32, 16><<<grid2, blk, 0, s>>>(d_output, d_input, d_logTable, height, width); break;
    }
  };
  // Reference: Shannon entropy of the window histogram in double,
  // H = log2(total) - sum(c log2 c) / total. __log2f is a fast approximation
  // (~2^-21 relative); values are <= 4.65: tolerance 1e-4 absolute.
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(output.data(), d_output, pix * sizeof(float), cudaMemcpyDeviceToHost));
    double clog[26];  // c * log2(c) in double, c = 0..25
    for (int c = 0; c <= 25; c++) clog[c] = c > 1 ? c * std::log2((double)c) : 0.0;
    for (int y = 0; y < height; y++)
      for (int x = 0; x < width; x++) {
        int count[16] = {0};
        int total = 0;
        for (int dy = -2; dy <= 2; dy++)
          for (int dx = -2; dx <= 2; dx++) {
            int xx = x + dx, yy = y + dy;
            if (xx >= 0 && yy >= 0 && yy < height && xx < width) {
              count[(int)input[(size_t)yy * width + xx]]++;
              total++;
            }
          }
        double s = 0;
        for (int k = 0; k < 16; k++) s += clog[count[k]];
        double want = std::log2((double)total) - s / total;
        if (!(std::fabs(output[(size_t)y * width + x] - want) <= 1e-4)) return false;
      }
    return true;
  };
  char extra[64];
  snprintf(extra, sizeof extra, "\"block_x\": %u, \"block_y\": %u", blk.x, blk.y);
  int rc = bench::run("hb_entropy", a, grid, launch, verify, extra);
  cudaFree(d_input); cudaFree(d_output); cudaFree(d_logTable);
  return rc;
}
