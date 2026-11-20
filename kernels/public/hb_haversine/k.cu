// Great-circle (haversine) distance in FP64 between n pairs of (lat, lon)
// points stored as double4: 2 sin, 2 cos (the compiler may CSE the repeated
// sin calls), sqrt and asin per pair. FP64 transcendental-heavy elementwise kernel.
// Origin: HeCBench haversine-cuda/distance.cu (+ macros from distance.h)
// @ 4426c9fbdbb5e54b3776bf04a72774f8da4973b3, kernel compute_haversine_distance.
// Licence (HeCBench haversine-cuda/LICENSE):
//   Copyright (c) 2020, NVIDIA CORPORATION.
//   Licensed under the Apache License, Version 2.0 (the "License");
//   you may not use this file except in compliance with the License.
//   You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
//   Unless required by applicable law or agreed to in writing, software
//   distributed under the License is distributed on an "AS IS" BASIS,
//   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//   Modified for this project: see meta.yaml "modifications".
// Build: nvcc -O3 -arch=sm_75 -I harness kernels/public/hb_haversine/k.cu -o build/public/hb_haversine
// Run:   build/public/hb_haversine --n N --block B   (N = number of point pairs, 40 B each)
#include <cmath>
#include <vector>

#include "bench_util.cuh"
#include "../common/hecbench_util.h"

#define DEGREE_TO_RADIAN  M_PI / 180.0
#define RADIAN_TO_DEGREE  180.0 / M_PI
#define EARTH_RADIUS_KM   6371.0

__global__ void compute_haversine_distance(
  const double4 *__restrict__ p,
        double*__restrict__ distance,
  const int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    auto ay = p[i].x * DEGREE_TO_RADIAN;  // a_lat
    auto ax = p[i].y * DEGREE_TO_RADIAN;  // a_lon
    auto by = p[i].z * DEGREE_TO_RADIAN;  // b_lat
    auto bx = p[i].w * DEGREE_TO_RADIAN;  // b_lon

    // haversine formula
    auto x        = (bx - ax) / 2.0;
    auto y        = (by - ay) / 2.0;
    auto sinysqrd = sin(y) * sin(y);
    auto sinxsqrd = sin(x) * sin(x);
    auto scale    = cos(ay) * cos(by);
    distance[i] = 2.0 * EARTH_RADIUS_KM * asin(sqrt(sinysqrd + sinxsqrd * scale));
  }
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "hb_haversine", "number of (point, reference point) pairs");
  hb::require_block_std("hb_haversine", a.block);
  hb::require(a.n < (1L << 31), "hb_haversine", "n must fit in int");
  const int n = (int)a.n;

  // Upstream reads 2^21 city locations from a file and pairs each with one of 6
  // reference cities. Here: random (lat, lon) points, each paired with one of 6
  // fixed random reference points (block-wise, as upstream).
  std::vector<double4> h_p(n);
  std::vector<double> h_d(n);
  hb::Rng rng(123);
  double ref[6][2];
  for (int c = 0; c < 6; c++) {
    ref[c][0] = rng.uniform_d() * 180.0 - 90.0;
    ref[c][1] = rng.uniform_d() * 360.0 - 180.0;
  }
  for (int i = 0; i < n; i++) {
    int c = (int)((long)i * 6 / n);
    h_p[i].x = rng.uniform_d() * 180.0 - 90.0;   // lat
    h_p[i].y = rng.uniform_d() * 360.0 - 180.0;  // lon
    h_p[i].z = ref[c][0];
    h_p[i].w = ref[c][1];
  }

  double4* d_p;
  double* d_d;
  CUDA_CHECK(cudaMalloc(&d_p, (size_t)n * sizeof(double4)));
  CUDA_CHECK(cudaMalloc(&d_d, (size_t)n * sizeof(double)));
  CUDA_CHECK(cudaMemcpy(d_p, h_p.data(), (size_t)n * sizeof(double4), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_d, 0xff, (size_t)n * sizeof(double)));

  const long grid = ((long)n + a.block - 1) / a.block;  // as upstream: (n+255)/256 with 256 threads
  auto launch = [&](cudaStream_t s) { compute_haversine_distance<<<grid, a.block, 0, s>>>(d_p, d_d, n); };
  // FP64 reference with the same formula (the host loop of upstream main.cu).
  // CUDA sin/cos/asin are within ~2 ulp; asin is ill-conditioned only next to
  // antipodal pairs, so: tolerance 1e-9 relative + 1e-6 km absolute.
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(h_d.data(), d_d, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++) {
      double ay = h_p[i].x * DEGREE_TO_RADIAN, ax = h_p[i].y * DEGREE_TO_RADIAN;
      double by = h_p[i].z * DEGREE_TO_RADIAN, bx = h_p[i].w * DEGREE_TO_RADIAN;
      double x = (bx - ax) / 2.0, y = (by - ay) / 2.0;
      double want = 2.0 * EARTH_RADIUS_KM *
                    std::asin(std::sqrt(std::sin(y) * std::sin(y) + std::sin(x) * std::sin(x) * (std::cos(ay) * std::cos(by))));
      if (!bench::close_rel(h_d[i], want, 1e-9, 1e-6)) return false;
    }
    return true;
  };
  int rc = bench::run("hb_haversine", a, grid, launch, verify);
  cudaFree(d_p); cudaFree(d_d);
  return rc;
}
