// Point-in-polygon test (crossing number) for n points against one fixed
// 600-vertex polygon: every thread loops over all 600 edges (vertex loads are
// warp-uniform -> broadcast), with one fp32 division per edge and a
// data-dependent branch. Compute-bound.
// Origin: HeCBench pnpoly-cuda/kernel.h (VERTICES from main.cu)
// @ 4426c9fbdbb5e54b3776bf04a72774f8da4973b3, kernel pnpoly_base.
// Licence (HeCBench pnpoly-cuda/LICENSE): Apache License, Version 2.0
//   (http://www.apache.org/licenses/LICENSE-2.0). Distributed on an "AS IS" BASIS,
//   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND. Modified for this project: see meta.yaml.
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/public/hb_pnpoly/k.cu -o build/public/hb_pnpoly
// Run:   build/public/hb_pnpoly --n N --block B   (N = number of points)
#include <cmath>
#include <random>
#include <vector>

#include "bench_util.cuh"
#include "../common/hecbench_util.h"

#define VERTICES 600

/*
 * This file contains the implementation of a kernel for the
 * point-in-polygon problem using the crossing number algorithm
 *
 * The kernel pnpoly_base is used for correctness checking.
 *
 * The algorithm used here is adapted from:
 *     'Inclusion of a Point in a Polygon', Dan Sunday, 2001
 *     (http://geomalgorithms.com/a03-_inclusion.html)
 *
 * Author: Ben van Werkhoven <b.vanwerkhoven@esciencecenter.nl>
 */

/*
 * The naive implementation is used for verifying correctness of the optimized implementation
 */
__global__ void pnpoly_base(
    int*__restrict__ bitmap,
    const float2*__restrict__ point,
    const float2*__restrict__ vertex,
    int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int c = 0;
    float2 p = point[i];

    int k = VERTICES-1;

    for (int j=0; j<VERTICES; k = j++) {    // edge from v to vp
      float2 vj = vertex[j];
      float2 vk = vertex[k];

      float slope = (vk.x-vj.x) / (vk.y-vj.y);

      if (((vj.y>p.y) != (vk.y>p.y)) &&            //if p is between vj and vk vertically
          (p.x < slope * (p.y-vj.y) + vj.x)) {   //if p.x crosses the line vj-vk when moved in positive x-direction
        c = !c;
      }
    }

    bitmap[i] = c; // 0 if even (out), and 1 if odd (in)
  }
}

// CPU crossing test for one point. Returns 0/1, or -1 if the result depends on
// whether slope*(p.y-vj.y)+vj.x is computed with or without an FMA (a point
// that lies within rounding distance of an edge).
static int pnpoly_cpu(float2 p, const std::vector<float2>& v) {
  int c_plain = 0, c_fma = 0;
  int k = VERTICES - 1;
  for (int j = 0; j < VERTICES; k = j++) {
    float2 vj = v[j], vk = v[k];
    float slope = (vk.x - vj.x) / (vk.y - vj.y);
    if ((vj.y > p.y) != (vk.y > p.y)) {
      volatile float prod = slope * (p.y - vj.y);  // volatile: force a separately rounded product
      if (p.x < prod + vj.x) c_plain = !c_plain;
      if (p.x < std::fma(slope, p.y - vj.y, vj.x)) c_fma = !c_fma;
    }
  }
  return c_plain == c_fma ? c_plain : -1;
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hb_pnpoly", "number of points (600-vertex polygon)");
  hb::require_block_std("hb_pnpoly", a.block);
  hb::require(a.n < (1L << 31), "hb_pnpoly", "n must fit in int");
  const int nPoints = (int)a.n;

  // as upstream: points ~ N(0,1)^2, vertices on the unit circle at random angles.
  // The polygon gets its own generator so it is the same for every n.
  std::default_random_engine rng(123), rng_v(321);
  std::normal_distribution<float> distribution(0, 1), distribution_v(0, 1);
  std::vector<float2> point(nPoints), vertex(VERTICES);
  for (int i = 0; i < nPoints; i++) {
    point[i].x = distribution(rng);
    point[i].y = distribution(rng);
  }
  for (int i = 0; i < VERTICES; i++) {
    float t = distribution_v(rng_v) * 2.f * M_PI;
    vertex[i].x = cosf(t);
    vertex[i].y = sinf(t);
  }

  float2 *d_point, *d_vertex;
  int* d_bitmap;
  CUDA_CHECK(cudaMalloc(&d_point, (size_t)nPoints * sizeof(float2)));
  CUDA_CHECK(cudaMalloc(&d_vertex, VERTICES * sizeof(float2)));
  CUDA_CHECK(cudaMalloc(&d_bitmap, (size_t)nPoints * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_point, point.data(), (size_t)nPoints * sizeof(float2), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_vertex, vertex.data(), VERTICES * sizeof(float2), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_bitmap, 0xff, (size_t)nPoints * sizeof(int)));

  const long grid = ((long)nPoints + a.block - 1) / a.block;  // as upstream
  auto launch = [&](cudaStream_t s) { pnpoly_base<<<grid, a.block, 0, s>>>(d_bitmap, d_point, d_vertex, nPoints); };
  // Exact check of every point (or of every k-th point when n > 2^20, CPU time):
  // points whose answer depends on FMA contraction (see pnpoly_cpu) only need to be 0/1.
  auto verify = [&]() {
    std::vector<int> got(nPoints);
    CUDA_CHECK(cudaMemcpy(got.data(), d_bitmap, (size_t)nPoints * sizeof(int), cudaMemcpyDeviceToHost));
    const int step = nPoints > (1 << 20) ? (nPoints + (1 << 20) - 1) / (1 << 20) : 1;
    for (int i = 0; i < nPoints; i++)
      if (got[i] != 0 && got[i] != 1) return false;
    for (int i = 0; i < nPoints; i += step) {
      int want = pnpoly_cpu(point[i], vertex);
      if (want >= 0 && got[i] != want) return false;
    }
    return true;
  };
  int rc = bench::run("hb_pnpoly", a, grid, launch, verify);
  cudaFree(d_point); cudaFree(d_vertex); cudaFree(d_bitmap);
  return rc;
}
