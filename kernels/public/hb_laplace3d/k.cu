// One Jacobi iteration of the 3D Laplace equation (7-point stencil, Dirichlet
// boundary) on an N x N x N fp32 grid. Each 2D thread block owns a
// BLOCK_X x BLOCK_Y column and marches in z, keeping 3 planes (+ halo) in
// shared memory; some threads also load one halo node (x-halos uncoalesced).
// Origin: HeCBench laplace3d-cuda/kernel.h @ 4426c9fbdbb5e54b3776bf04a72774f8da4973b3,
// kernel laplace3d (BSD-3-Clause; Copyright (c) 2020 Argonne National Laboratory,
// 2020- Oak Ridge National Laboratory (Zheming Jin); after M. Giles' laplace3d example).
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/public/hb_laplace3d/k.cu -o build/public/hb_laplace3d
// Run:   build/public/hb_laplace3d --n N --block B   (N = grid side; B -> 2D block 8x8,16x8,16x16,32x16,32x32)
#include <vector>

#include "bench_util.cuh"
#include "../common/hecbench_util.h"

// define kernel block size
// (upstream: #define BLOCK_X 32 / #define BLOCK_Y 8; here BLOCK_X and BLOCK_Y are
// template parameters and the macros below expand to expressions in them)

#define IOFF  1
#define JOFF (BLOCK_X+2)
#define KOFF (BLOCK_X+2)*(BLOCK_Y+2)
#define INDEX(i,j,j_off)  (i + (j) * (j_off))

// device code

template <int BLOCK_X, int BLOCK_Y>
__global__ void laplace3d(int NX, int NY, int NZ, int pitch,
                          const float *__restrict__ d_u1,
                                float *__restrict__ d_u2)
{
  int   indg, indg_h, indg0;
  int   i, j, k, ind, ind_h, halo, active;
  float u2, sixth=1.0f/6.0f;

  int NXM1 = NX-1;
  int NYM1 = NY-1;
  int NZM1 = NZ-1;

  //
  // define local array offsets
  //

  __shared__ float u1[3*KOFF];

  //
  // first set up indices for halos
  //
  const int threadIdx_x = threadIdx.x;
  const int threadIdx_y = threadIdx.y;
  const int blockIdx_x = blockIdx.x;
  const int blockIdx_y = blockIdx.y;

  k    = threadIdx_x + threadIdx_y*BLOCK_X;
  halo = k < 2*(BLOCK_X+BLOCK_Y+2);

  if (halo) {
    if (threadIdx_y<2) {               // y-halos (coalesced)
      i = threadIdx_x;
      j = threadIdx_y*(BLOCK_Y+1) - 1;
    }
    else {                             // x-halos (not coalesced)
      i = (k%2)*(BLOCK_X+1) - 1;
      j =  k/2 - BLOCK_X - 1;
    }

    ind_h  = INDEX(i+1,j+1,JOFF) + KOFF;

    i      = INDEX(i,blockIdx_x,BLOCK_X);   // global indices
    j      = INDEX(j,blockIdx_y,BLOCK_Y);
    indg_h = INDEX(i,j,pitch);

    halo   =  (i>=0) && (i<NX) && (j>=0) && (j<NY);
  }

  //
  // then set up indices for main block
  //

  i    = threadIdx_x;
  j    = threadIdx_y;
  ind  = INDEX(i+1,j+1,JOFF) + KOFF;

  i    = INDEX(i,blockIdx_x,BLOCK_X);     // global indices
  j    = INDEX(j,blockIdx_y,BLOCK_Y);
  indg = INDEX(i,j,pitch);

  active = (i<NX) && (j<NY);

  //
  // read initial plane of u1 array
  //

  if (active) u1[ind+KOFF] = d_u1[indg];
  if (halo) u1[ind_h+KOFF] = d_u1[indg_h];

  //
  // loop over k-planes
  //

  for (k=0; k<NZ; k++) {

    // move two planes down and read in new plane k+1

    if (active) {
      indg0 = indg;
      indg  = INDEX(indg,NY,pitch);
      u1[ind-KOFF] = u1[ind];
      u1[ind]      = u1[ind+KOFF];
      if (k<NZM1)
        u1[ind+KOFF] = d_u1[indg];
    }

    if (halo) {
      indg_h = INDEX(indg_h,NY,pitch);
      u1[ind_h-KOFF] = u1[ind_h];
      u1[ind_h]      = u1[ind_h+KOFF];
      if (k<NZM1)
        u1[ind_h+KOFF] = d_u1[indg_h];
    }

    __syncthreads();

  //
  // perform Jacobi iteration to set values in u2
  //

    if (active) {
      if (i==0 || i==NXM1 || j==0 || j==NYM1 || k==0 || k==NZM1) {
        u2 = u1[ind];          // Dirichlet b.c.'s
      }
      else {
        u2 = ( u1[ind-IOFF] + u1[ind+IOFF]
             + u1[ind-JOFF] + u1[ind+JOFF]
             + u1[ind-KOFF] + u1[ind+KOFF] ) * sixth;
      }
      d_u2[indg0] = u2;
    }

    __syncthreads();

  }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hb_laplace3d", "grid side N (N x N x N floats)");
  hb::require_block_std("hb_laplace3d", a.block);
  hb::require(a.n >= 3 && a.n <= 1024, "hb_laplace3d", "n must be in [3, 1024] (N^3 fits in int)");
  const int NX = (int)a.n, NY = (int)a.n, NZ = (int)a.n;
  const int pitch = NX;
  const size_t cells = (size_t)NX * NY * NZ;
  const size_t bytes = cells * sizeof(float);

  std::vector<float> h_u1(cells), h_u2(cells);
  hb::Rng rng(123);
  for (size_t i = 0; i < cells; i++) h_u1[i] = rng.uniform();

  float *d_u1, *d_u2;
  CUDA_CHECK(cudaMalloc(&d_u1, bytes));
  CUDA_CHECK(cudaMalloc(&d_u2, bytes));
  CUDA_CHECK(cudaMemcpy(d_u1, h_u1.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_u2, 0xff, bytes));

  const dim3 blk = hb::block2d(a.block);
  const dim3 dimGrid(1 + (NX - 1) / blk.x, 1 + (NY - 1) / blk.y);  // as upstream
  const long grid = (long)dimGrid.x * dimGrid.y;
  auto launch = [&](cudaStream_t s) {
    switch (a.block) {
      case 64: laplace3d<8, 8><<<dimGrid, blk, 0, s>>>(NX, NY, NZ, pitch, d_u1, d_u2); break;
      case 128: laplace3d<16, 8><<<dimGrid, blk, 0, s>>>(NX, NY, NZ, pitch, d_u1, d_u2); break;
      case 256: laplace3d<16, 16><<<dimGrid, blk, 0, s>>>(NX, NY, NZ, pitch, d_u1, d_u2); break;
      case 512: laplace3d<32, 16><<<dimGrid, blk, 0, s>>>(NX, NY, NZ, pitch, d_u1, d_u2); break;
      case 1024: laplace3d<32, 32><<<dimGrid, blk, 0, s>>>(NX, NY, NZ, pitch, d_u1, d_u2); break;
    }
  };
  // fp32 reference with the same summation order; tolerance 1e-5 rel + 1e-6 abs (values in [0,1]).
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(h_u2.data(), d_u2, bytes, cudaMemcpyDeviceToHost));
    const float sixth = 1.0f / 6.0f;
    const size_t sj = NX, sk = (size_t)NX * NY;
    for (int k = 0; k < NZ; k++)
      for (int j = 0; j < NY; j++)
        for (int i = 0; i < NX; i++) {
          size_t ind = i + j * sj + k * sk;
          float want;
          if (i == 0 || i == NX - 1 || j == 0 || j == NY - 1 || k == 0 || k == NZ - 1)
            want = h_u1[ind];
          else
            want = (h_u1[ind - 1] + h_u1[ind + 1] + h_u1[ind - sj] + h_u1[ind + sj] +
                    h_u1[ind - sk] + h_u1[ind + sk]) * sixth;
          if (!bench::close_rel(h_u2[ind], want, 1e-5, 1e-6)) return false;
        }
    return true;
  };
  char extra[64];
  snprintf(extra, sizeof extra, "\"block_x\": %u, \"block_y\": %u", blk.x, blk.y);
  int rc = bench::run("hb_laplace3d", a, grid, launch, verify, extra);
  cudaFree(d_u1); cudaFree(d_u2);
  return rc;
}
