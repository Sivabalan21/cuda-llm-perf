// LayerNorm forward (llm.c style): one warp per row of C=768 floats; two-pass
// mean / variance with cooperative-groups warp reduces, then
// out = (x - mean) * rstd * weight + bias with streaming loads/stores (__ldcs/__stcs).
// Origin: HeCBench layernorm-cuda/main.cu @ 4426c9fbdbb5e54b3776bf04a72774f8da4973b3,
// kernel layernorm_forward_kernel1 (MIT licence, see below).
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/public/hb_layernorm/k.cu -o build/public/hb_layernorm
// Run:   build/public/hb_layernorm --n N --block B   (N = number of rows B*T; each row has C=768 floats)
//
// ---- licence of the kernel code (HeCBench layernorm-cuda/LICENSE) ----
// MIT License
//
// Copyright (c) 2024 Andrej Karpathy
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

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include "bench_util.cuh"
#include "../common/hecbench_util.h"

#define CHANNELS 768  // upstream default run: ./main 8 1024 768 2000

__global__ void layernorm_forward_kernel1(float* __restrict__ out, float* __restrict__ mean, float* __restrict__ rstd,
                                    const float*  __restrict__ inp, const float*  __restrict__ weight,
                                    const float* __restrict__ bias, int N, int C) {
    namespace cg = cooperative_groups;
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    // meta_group_size is the number of warps in a block, and meta_group_rank is the warp index
    int idx = blockIdx.x * warp.meta_group_size() + warp.meta_group_rank();
    if(idx >= N) {
        return;
    }

    // the row of input that this group of threads is responsible for
    const float* x = inp + idx * C;

    // mean
    float sum = 0.0f;
    for (int i = warp.thread_rank(); i < C; i += warp.size()) {
        sum += x[i];
    }
    sum = cg::reduce(warp, sum, cg::plus<float>{});
    float m = sum / C;
    if(warp.thread_rank() == 0 && mean != nullptr) {
        __stcs(mean + idx, m);
    }

    // rstd
    sum = 0.0f;
    for (int i = warp.thread_rank(); i < C; i += warp.size()) {
        float diff = x[i] - m;
        sum += diff * diff;
    }
    sum = cg::reduce(warp, sum, cg::plus<float>{});
    float s = rsqrtf(sum / C + 1e-5f);
    if(warp.thread_rank() == 0 && rstd != nullptr) {
        __stcs(rstd + idx, s);
    }

    // final normalization and scaling by weight/bias
    float* o = out + idx * C;
    for (int c = warp.thread_rank(); c < C; c += warp.size()) {
        // load and store using the .cs "streaming" hint to the compiler,
        // indicating that this data will not be reused soon, and can be streamed through the caches
        // this allows the threads to get more cache-hits for the (shared) weight and bias parameters
        float n = s * (__ldcs(x+c) - m);
        __stcs(o+c, n * weight[c] + bias[c]);
    }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hb_layernorm", "number of rows (each row = 768 floats)");
  hb::require_block_std("hb_layernorm", a.block);
  hb::require(a.n * (long)CHANNELS < (1L << 31), "hb_layernorm", "n * 768 must fit in int");
  const int N = (int)a.n, C = CHANNELS;
  const size_t nel = (size_t)N * C;

  // inputs in [-1, 1) as upstream make_random_float
  std::vector<float> inp(nel), weight(C), bias(C), out(nel), mean(N), rstd(N);
  hb::Rng rng(0);
  for (size_t i = 0; i < nel; i++) inp[i] = rng.uniform(-1.f, 1.f);
  for (int i = 0; i < C; i++) weight[i] = rng.uniform(-1.f, 1.f);
  for (int i = 0; i < C; i++) bias[i] = rng.uniform(-1.f, 1.f);

  float *d_out, *d_mean, *d_rstd, *d_inp, *d_weight, *d_bias;
  CUDA_CHECK(cudaMalloc(&d_out, nel * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_mean, N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_rstd, N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_inp, nel * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_weight, C * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_bias, C * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_inp, inp.data(), nel * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_weight, weight.data(), C * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bias, bias.data(), C * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_out, 0xff, nel * sizeof(float)));  // NaN: kernel must overwrite
  CUDA_CHECK(cudaMemset(d_mean, 0xff, N * sizeof(float)));
  CUDA_CHECK(cudaMemset(d_rstd, 0xff, N * sizeof(float)));

  const long grid = ((long)N * 32 + a.block - 1) / a.block;  // as upstream: ceil_div(N * 32, block_size)
  auto launch = [&](cudaStream_t s) {
    layernorm_forward_kernel1<<<grid, a.block, 0, s>>>(d_out, d_mean, d_rstd, d_inp, d_weight, d_bias, N, C);
  };
  // Reference in double. fp32 sums of 768 values in [-1,1] and rsqrtf (<= 2 ulp):
  // errors ~1e-6; tolerance 1e-4 relative + 1e-4 absolute (|out| <= ~4).
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(out.data(), d_out, nel * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(mean.data(), d_mean, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(rstd.data(), d_rstd, N * sizeof(float), cudaMemcpyDeviceToHost));
    for (int r = 0; r < N; r++) {
      const float* x = &inp[(size_t)r * C];
      double m = 0, v = 0;
      for (int c = 0; c < C; c++) m += x[c];
      m /= C;
      for (int c = 0; c < C; c++) v += (x[c] - m) * (x[c] - m);
      double s = 1.0 / std::sqrt(v / C + 1e-5);
      if (!bench::close_rel(mean[r], m, 1e-4, 1e-5)) return false;
      if (!bench::close_rel(rstd[r], s, 1e-4, 1e-5)) return false;
      for (int c = 0; c < C; c++) {
        double want = s * (x[c] - m) * weight[c] + bias[c];
        if (!bench::close_rel(out[(size_t)r * C + c], want, 1e-4, 1e-4)) return false;
      }
    }
    return true;
  };
  char extra[64];
  snprintf(extra, sizeof extra, "\"channels\": %d", C);
  int rc = bench::run("hb_layernorm", a, grid, launch, verify, extra);
  cudaFree(d_out); cudaFree(d_mean); cudaFree(d_rstd); cudaFree(d_inp); cudaFree(d_weight); cudaFree(d_bias);
  return rc;
}
