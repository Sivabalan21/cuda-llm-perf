// One Jacobi step of the 2D heat (Laplace) equation on an L x L periodic grid:
// out = norm*in + delta*(4 neighbours). Naive: one thread per site, 1D grid,
// x = i % L and y = i / L, periodic neighbours via integer modulo.
// Origin: HeCBench heat2d-cuda/main.cu @ 4426c9fbdbb5e54b3776bf04a72774f8da4973b3,
// kernel dev_lapl_iter (BSD-3-Clause; Copyright (c) 2020 Argonne National
// Laboratory, 2020- Oak Ridge National Laboratory (Zheming Jin); originally from
// the Cyprus RPF project "GPU Clusterware").
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/public/hb_heat2d/k.cu -o build/public/hb_heat2d
// Run:   build/public/hb_heat2d --n N --block B   (N = side length L of the L x L grid, multiple of 32)
#include <vector>

#include "bench_util.cuh"
#include "../common/hecbench_util.h"

/*
 * Naive implementation of a single iteration of the lapl
 * equation. Each thread takes one site of the output array
 */
__global__ void dev_lapl_iter(float *out, const float *in, const float delta, const float norm, const int Lx, const int Ly)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int x = i % Lx;
  int y = i / Lx;
  int v00 = y*Lx + x;
  int v0p = y*Lx + (x + 1)%Lx;
  int v0m = y*Lx + (Lx + x - 1)%Lx;
  int vp0 = ((y+1)%Ly)*Lx + x;
  int vm0 = ((Ly+y-1)%Ly)*Lx + x;
  out[v00] = norm*in[v00] + delta*(in[v0p] + in[v0m] + in[vp0] + in[vm0]);
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hb_heat2d", "side length L of the L x L grid (multiple of 32)");
  hb::require_block_std("hb_heat2d", a.block);
  hb::require(a.n % 32 == 0 && a.n <= 46336, "hb_heat2d", "n must be a multiple of 32 and <= 46336 (L*L fits in int)");
  const int Lx = (int)a.n, Ly = (int)a.n;
  const size_t sites = (size_t)Lx * Ly;

  /* Fixed "sigma" (as upstream) */
  const float sigma = 0.01;
  const float xdelta = sigma / (1.0+4.0*sigma);
  const float xnorm = 1.0/(1.0+4.0*sigma);

  std::vector<float> h_in(sites), h_out(sites);
  hb::Rng rng(123);
  for (size_t i = 0; i < sites; i++) h_in[i] = rng.uniform();

  float *d_in, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in, sites * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, sites * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), sites * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_out, 0xff, sites * sizeof(float)));

  // as upstream: (Lx*Ly / threads) blocks, no tail (L multiple of 32 -> L*L multiple of 1024)
  const long grid = (long)(sites / a.block);
  auto launch = [&](cudaStream_t s) {
    dev_lapl_iter<<<grid, a.block, 0, s>>>(d_out, d_in, xdelta, xnorm, Lx, Ly);
  };
  // fp32 reference with the same expression; only FMA contraction can differ
  // (a few ulp): tolerance 1e-5 relative + 1e-6 absolute (values in [0,1]).
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, sites * sizeof(float), cudaMemcpyDeviceToHost));
    for (int y = 0; y < Ly; y++)
      for (int x = 0; x < Lx; x++) {
        size_t v00 = (size_t)y*Lx + x;
        size_t v0p = (size_t)y*Lx + (x + 1)%Lx;
        size_t v0m = (size_t)y*Lx + (Lx + x - 1)%Lx;
        size_t vp0 = (size_t)((y+1)%Ly)*Lx + x;
        size_t vm0 = (size_t)((Ly+y-1)%Ly)*Lx + x;
        float want = xnorm*h_in[v00] + xdelta*(h_in[v0p] + h_in[v0m] + h_in[vp0] + h_in[vm0]);
        if (!bench::close_rel(h_out[v00], want, 1e-5, 1e-6)) return false;
      }
    return true;
  };
  int rc = bench::run("hb_heat2d", a, grid, launch, verify);
  cudaFree(d_in); cudaFree(d_out);
  return rc;
}
