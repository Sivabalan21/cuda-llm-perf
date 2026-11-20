// Copyright (c) 2019-2020, NVIDIA CORPORATION.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Lomb-Scargle periodogram (cuSignal port): for each of n frequencies, a loop
// over all 1000 samples with one sincosf and 5 FMAs per sample, then atan2f and
// another sincosf. Grid-stride loop over frequencies. Compute-bound (fp32 sincosf).
// Origin: HeCBench lombscargle-cuda/main.cu @ 4426c9fbdbb5e54b3776bf04a72774f8da4973b3,
// kernel lombscargle (Apache-2.0, header above). Modified for this project: see meta.yaml.
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/public/hb_lombscargle/k.cu -o build/public/hb_lombscargle
// Run:   build/public/hb_lombscargle --n N --block B   (N = number of frequencies; 1000 samples)
#include <algorithm>
#include <cmath>
#include <vector>

#include "bench_util.cuh"
#include "../common/hecbench_util.h"

__global__ void lombscargle( const int x_shape,
    const int freqs_shape,
    const float *__restrict__ x,
    const float *__restrict__ y,
    const float *__restrict__ freqs,
    float *__restrict__ pgram,
    const float y_dot )
{
  const int tx  = ( blockIdx.x * blockDim.x + threadIdx.x ) ;
  const int stride = ( blockDim.x * gridDim.x ) ;

  for ( int tid = tx; tid < freqs_shape; tid += stride ) {

    float freq = freqs[tid] ;

    float xc = 0;
    float xs = 0;
    float cc = 0;
    float ss = 0;
    float cs = 0;
    float c;
    float s;

    for ( int j = 0; j < x_shape; j++ ) {
      sincosf( freq * x[j], &s, &c );
      xc += y[j] * c;
      xs += y[j] * s;
      cc += c * c;
      ss += s * s;
      cs += c * s;
    }

    float c_tau;
    float s_tau;
    float tau = atan2f( 2.0f * cs, cc - ss ) / ( 2.0f * freq ) ;
    sincosf( freq * tau, &s_tau, &c_tau );
    float c_tau2 = c_tau * c_tau ;
    float s_tau2 = s_tau * s_tau ;
    float cs_tau = 2.0f * c_tau * s_tau ;

    pgram[tid] = ( 0.5f * ( ( ( c_tau * xc + s_tau * xs ) * ( c_tau * xc + s_tau * xs ) /
            ( c_tau2 * cc + cs_tau * cs + s_tau2 * ss ) ) +
          ( ( c_tau * xs - s_tau * xc ) * ( c_tau * xs - s_tau * xc ) /
            ( c_tau2 * ss - cs_tau * cs + s_tau2 * cc ) ) ) ) * y_dot;
  }
}

// Reference in double (the periodogram does not depend on the choice of tau,
// so it is evaluated from the double sums directly with tau from atan2).
// The argument freq*x[j] is formed in fp32 exactly as on the GPU.
static double lombscargle_ref(int x_shape, const float* x, const float* y, float freq, float y_dot) {
  double xc = 0, xs = 0, cc = 0, ss = 0, cs = 0;
  for (int j = 0; j < x_shape; j++) {
    float arg = freq * x[j];
    double c = std::cos((double)arg), s = std::sin((double)arg);
    xc += y[j] * c; xs += y[j] * s; cc += c * c; ss += s * s; cs += c * s;
  }
  double tau = std::atan2(2.0 * cs, cc - ss) / (2.0 * freq);
  double c_tau = std::cos(freq * tau), s_tau = std::sin(freq * tau);
  double c_tau2 = c_tau * c_tau, s_tau2 = s_tau * s_tau, cs_tau = 2.0 * c_tau * s_tau;
  double p1 = (c_tau * xc + s_tau * xs);
  double p2 = (c_tau * xs - s_tau * xc);
  return 0.5 * (p1 * p1 / (c_tau2 * cc + cs_tau * cs + s_tau2 * ss) +
                p2 * p2 / (c_tau2 * ss - cs_tau * cs + s_tau2 * cc)) * y_dot;
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hb_lombscargle", "number of frequencies (1000 samples each)");
  hb::require_block_std("hb_lombscargle", a.block);
  hb::require(a.n < (1L << 31), "hb_lombscargle", "n must fit in int");
  const int x_shape = 1000;  // as upstream
  const int freqs_shape = (int)a.n;

  // as upstream: y = A sin(w x + phi) sampled at 1000 points in [0.01, 31.4),
  // frequencies evenly spaced in [0.01, 10)
  const float A = 2.f;
  const float w = 1.0f;
  const float phi = 1.57f;
  std::vector<float> x(x_shape), y(x_shape), f(freqs_shape), p(freqs_shape);
  for (int i = 0; i < x_shape; i++) x[i] = 0.01f + i*(31.4f - 0.01f)/x_shape;
  for (int i = 0; i < x_shape; i++) y[i] = A * sinf(w*x[i]+phi);
  for (int i = 0; i < freqs_shape; i++) f[i] = 0.01f + i*(10.f-0.01f)/freqs_shape;
  const float y_dot = 2.0f/1.5f;

  float *d_x, *d_y, *d_f, *d_p;
  CUDA_CHECK(cudaMalloc(&d_x, sizeof(float) * x_shape));
  CUDA_CHECK(cudaMalloc(&d_y, sizeof(float) * x_shape));
  CUDA_CHECK(cudaMalloc(&d_f, sizeof(float) * (size_t)freqs_shape));
  CUDA_CHECK(cudaMalloc(&d_p, sizeof(float) * (size_t)freqs_shape));
  CUDA_CHECK(cudaMemcpy(d_x, x.data(), sizeof(float) * x_shape, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_y, y.data(), sizeof(float) * x_shape, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_f, f.data(), sizeof(float) * (size_t)freqs_shape, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_p, 0xff, sizeof(float) * (size_t)freqs_shape));

  // one frequency per thread (upstream launches (n+255)/256*256 blocks of 256, i.e. 256x too many)
  const long grid = ((long)freqs_shape + a.block - 1) / a.block;
  auto launch = [&](cudaStream_t s) {
    lombscargle<<<grid, a.block, 0, s>>>(x_shape, freqs_shape, d_x, d_y, d_f, d_p, y_dot);
  };
  // fp32 sums of 1000 terms vs double reference: tolerance 2e-3 relative plus
  // 1e-3 * max|reference| absolute (cancellation in the small denominators).
  // For n > 65536 a fixed sample of every k-th frequency is checked (CPU time).
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(p.data(), d_p, sizeof(float) * (size_t)freqs_shape, cudaMemcpyDeviceToHost));
    const int step = freqs_shape > 65536 ? (freqs_shape + 65535) / 65536 : 1;
    std::vector<double> want;
    double maxref = 0;
    for (int i = 0; i < freqs_shape; i += step) {
      want.push_back(lombscargle_ref(x_shape, x.data(), y.data(), f[i], y_dot));
      maxref = std::max(maxref, std::fabs(want.back()));
    }
    size_t k = 0;
    for (int i = 0; i < freqs_shape; i += step, k++)
      if (!bench::close_rel(p[i], want[k], 2e-3, 1e-3 * maxref)) return false;
    return true;
  };
  char extra[64];
  snprintf(extra, sizeof extra, "\"x_shape\": %d", x_shape);
  int rc = bench::run("hb_lombscargle", a, grid, launch, verify, extra);
  cudaFree(d_x); cudaFree(d_y); cudaFree(d_f); cudaFree(d_p);
  return rc;
}
