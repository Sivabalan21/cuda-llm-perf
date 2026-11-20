// Recursive (Deriche IIR) Gaussian blur, column pass, on an N x N RGBA8 image: one thread per
// image column runs a causal pass top->bottom and an anti-causal pass bottom->top
// (sequential over rows; neighbouring threads read neighbouring pixels, so loads coalesce).
// Origin: NVIDIA/cuda-samples cpp/5_Domain_Specific/recursiveGaussian/recursiveGaussian_kernel.cuh @ 0ec046d5e99d7214cc8e9fbac2cc1e66f3019878, kernel d_recursiveGaussian_rgba (BSD-3-Clause)
// Kernel code (and rgbaFloatToInt / rgbaIntToFloat) copied unchanged; the float4 operators it
// needs from helper_math.h are re-implemented in kernels/public/common/samples_helper_math.h.
// Host code is new; filter coefficients computed as in recursiveGaussian_cuda.cu
// gaussianFilterRGBA (sigma = 10, order = 0: upstream defaults). Only the column pass
// (the first d_recursiveGaussian_rgba launch of gaussianFilterRGBA) is timed.
// Build: nvcc -O3 -arch=sm_75 -Xptxas -v -I harness kernels/public/cs_recursive_gaussian/k.cu -o build/kernels/cs_recursive_gaussian
// Run:   build/kernels/cs_recursive_gaussian --n N --block B   (N = image width = height, RGBA8 pixels)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"
#include "../common/samples_helper_math.h"

typedef unsigned int uint;

// ---- begin upstream code (recursiveGaussian_kernel.cuh lines 46, 76-99, 152-233) ----
#define CLAMP_TO_EDGE 1


// RGBA version
// reads from 32-bit uint array holding 8-bit RGBA

// convert floating point rgba color to 32-bit integer
__device__ uint rgbaFloatToInt(float4 rgba)
{
    rgba.x = __saturatef(rgba.x); // clamp to [0.0, 1.0]
    rgba.y = __saturatef(rgba.y);
    rgba.z = __saturatef(rgba.z);
    rgba.w = __saturatef(rgba.w);
    return (uint(rgba.w * 255) << 24) | (uint(rgba.z * 255) << 16) | (uint(rgba.y * 255) << 8) | uint(rgba.x * 255);
}

// convert from 32-bit int to float4
__device__ float4 rgbaIntToFloat(uint c)
{
    float4 rgba;
    rgba.x = (c & 0xff) / 255.0f;
    rgba.y = ((c >> 8) & 0xff) / 255.0f;
    rgba.z = ((c >> 16) & 0xff) / 255.0f;
    rgba.w = ((c >> 24) & 0xff) / 255.0f;
    return rgba;
}


/*
  recursive Gaussian filter

  parameters:
  id - pointer to input data (RGBA image packed into 32-bit integers)
  od - pointer to output data
  w  - image width
  h  - image height
  a0-a3, b1, b2, coefp, coefn - filter parameters
*/

__global__ void d_recursiveGaussian_rgba(uint *id,
                                         uint *od,
                                         int   w,
                                         int   h,
                                         float a0,
                                         float a1,
                                         float a2,
                                         float a3,
                                         float b1,
                                         float b2,
                                         float coefp,
                                         float coefn)
{
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;

    if (x >= w)
        return;

    id += x; // advance pointers to correct column
    od += x;

    // forward pass
    float4 xp = make_float4(0.0f); // previous input
    float4 yp = make_float4(0.0f); // previous output
    float4 yb = make_float4(0.0f); // previous output by 2
#if CLAMP_TO_EDGE
    xp = rgbaIntToFloat(*id);
    yb = coefp * xp;
    yp = yb;
#endif

    for (int y = 0; y < h; y++) {
        float4 xc = rgbaIntToFloat(*id);
        float4 yc = a0 * xc + a1 * xp - b1 * yp - b2 * yb;
        *od       = rgbaFloatToInt(yc);
        id += w;
        od += w; // move to next row
        xp = xc;
        yb = yp;
        yp = yc;
    }

    // reset pointers to point to last element in column
    id -= w;
    od -= w;

    // reverse pass
    // ensures response is symmetrical
    float4 xn = make_float4(0.0f);
    float4 xa = make_float4(0.0f);
    float4 yn = make_float4(0.0f);
    float4 ya = make_float4(0.0f);
#if CLAMP_TO_EDGE
    xn = xa = rgbaIntToFloat(*id);
    yn      = coefn * xn;
    ya      = yn;
#endif

    for (int y = h - 1; y >= 0; y--) {
        float4 xc = rgbaIntToFloat(*id);
        float4 yc = a2 * xn + a3 * xa - b1 * yn - b2 * ya;
        xa        = xn;
        xn        = xc;
        ya        = yn;
        yn        = yc;
        *od       = rgbaFloatToInt(rgbaIntToFloat(*od) + yc);
        id -= w;
        od -= w; // move to previous row
    }
}
// ---- end upstream code ----

// ---- host reference: the same float operations, in the same order ----
static float sat_h(float x) { return x > 0.0f ? (x < 1.0f ? x : 1.0f) : 0.0f; }  // __saturatef (NaN -> 0)
static uint rgbaFloatToInt_h(float4 rgba) {
  rgba.x = sat_h(rgba.x); rgba.y = sat_h(rgba.y); rgba.z = sat_h(rgba.z); rgba.w = sat_h(rgba.w);
  return (uint(rgba.w * 255) << 24) | (uint(rgba.z * 255) << 16) | (uint(rgba.y * 255) << 8) | uint(rgba.x * 255);
}
static float4 rgbaIntToFloat_h(uint c) {
  float4 rgba;
  rgba.x = (c & 0xff) / 255.0f;
  rgba.y = ((c >> 8) & 0xff) / 255.0f;
  rgba.z = ((c >> 16) & 0xff) / 255.0f;
  rgba.w = ((c >> 24) & 0xff) / 255.0f;
  return rgba;
}
// All columns at once, row by row (cache friendly); per column this is exactly the
// kernel's sequence of float operations.
static void columns_cpu(const uint* id, uint* od, int w, int h, float a0, float a1, float a2, float a3, float b1,
                        float b2, float coefp, float coefn) {
  std::vector<float4> xp(w), yp(w), yb(w);
  for (int x = 0; x < w; x++) {  // CLAMP_TO_EDGE
    xp[x] = rgbaIntToFloat_h(id[x]);
    yb[x] = coefp * xp[x];
    yp[x] = yb[x];
  }
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      float4 xc = rgbaIntToFloat_h(id[(size_t)y * w + x]);
      float4 yc = a0 * xc + a1 * xp[x] - b1 * yp[x] - b2 * yb[x];
      od[(size_t)y * w + x] = rgbaFloatToInt_h(yc);
      xp[x] = xc; yb[x] = yp[x]; yp[x] = yc;
    }
  std::vector<float4>& xn = xp; std::vector<float4>& yn = yp;  // reuse storage
  std::vector<float4> xa(w), ya(w);
  for (int x = 0; x < w; x++) {
    xn[x] = xa[x] = rgbaIntToFloat_h(id[(size_t)(h - 1) * w + x]);
    yn[x] = coefn * xn[x];
    ya[x] = yn[x];
  }
  for (int y = h - 1; y >= 0; y--)
    for (int x = 0; x < w; x++) {
      float4 xc = rgbaIntToFloat_h(id[(size_t)y * w + x]);
      float4 yc = a2 * xn[x] + a3 * xa[x] - b1 * yn[x] - b2 * ya[x];
      xa[x] = xn[x]; xn[x] = xc; ya[x] = yn[x]; yn[x] = yc;
      od[(size_t)y * w + x] = rgbaFloatToInt_h(rgbaIntToFloat_h(od[(size_t)y * w + x]) + yc);
    }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "cs_recursive_gaussian", "image width = height (RGBA8 pixels, N x N)");
  if (a.n < 2 || a.n > 32768) { fprintf(stderr, "cs_recursive_gaussian: n must be in [2, 32768]\n"); return 2; }
  const int width = (int)a.n, height = (int)a.n;
  const size_t npix = (size_t)width * height;

  // upstream gaussianFilterRGBA, order 0
  const float sigma = 10.0f;
  const float nsigma = sigma < 0.1f ? 0.1f : sigma, alpha = 1.695f / nsigma, ema = (float)std::exp(-alpha),
              ema2 = (float)std::exp(-2 * alpha), b1 = -2 * ema, b2 = ema2;
  const float k = (1 - ema) * (1 - ema) / (1 + 2 * alpha * ema - ema2);
  const float a0 = k, a1 = k * (alpha - 1) * ema, a2 = k * (alpha + 1) * ema, a3 = -k * ema2;
  const float coefp = (a0 + a1) / (1 + b1 + b2), coefn = (a2 + a3) / (1 + b1 + b2);

  std::vector<uint> hIn(npix), hOut(npix), hRef(npix);
  srand(12345);
  for (size_t i = 0; i < npix; i++)  // random RGBA8 pixels
    hIn[i] = ((uint)rand() & 0xffffu) | (((uint)rand() & 0xffffu) << 16);
  uint *d_img, *d_temp;
  CUDA_CHECK(cudaMalloc(&d_img, npix * sizeof(uint)));
  CUDA_CHECK(cudaMalloc(&d_temp, npix * sizeof(uint)));
  CUDA_CHECK(cudaMemcpy(d_img, hIn.data(), npix * sizeof(uint), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_temp, 0, npix * sizeof(uint)));

  const int nthreads = a.block;
  const long blocks = (width + nthreads - 1) / nthreads;  // upstream iDivUp(width, nthreads)
  auto launch = [&](cudaStream_t s) {
    d_recursiveGaussian_rgba<<<blocks, nthreads, 0, s>>>(d_img, d_temp, width, height, a0, a1, a2, a3, b1, b2,
                                                         coefp, coefn);
  };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(hOut.data(), d_temp, npix * sizeof(uint), cudaMemcpyDeviceToHost));
    // The host repeats the kernel's float operations; the GPU may fuse multiply-adds (FMA),
    // and the forward result is quantised to 8 bits before the backward pass adds to it, so
    // a channel can differ by 1 after each pass: allow |diff| <= 2 per 8-bit channel.
    columns_cpu(hIn.data(), hRef.data(), width, height, a0, a1, a2, a3, b1, b2, coefp, coefn);
    for (size_t i = 0; i < npix; i++)
      for (int c = 0; c < 32; c += 8) {
        int g = (hOut[i] >> c) & 0xff, r = (hRef[i] >> c) & 0xff;
        if (abs(g - r) > 2) {
          fprintf(stderr, "pixel %zu channel %d: got %d want %d\n", i, c / 8, g, r);
          return false;
        }
      }
    return true;
  };
  int rc = bench::run("cs_recursive_gaussian", a, blocks, launch, verify);
  cudaFree(d_img); cudaFree(d_temp);
  return rc;
}
