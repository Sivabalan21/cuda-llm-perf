// All-pairs gravitational n-body step (fp32): each thread owns one body, loops over all
// n bodies in tiles of blockDim.x staged in shared memory (20 flops + rsqrtf per pair),
// then updates its velocity and writes the new position. O(n^2) work, compute bound.
// Origin: NVIDIA/cuda-samples cpp/5_Domain_Specific/nbody/bodysystemcuda.cu @ 0ec046d5e99d7214cc8e9fbac2cc1e66f3019878, kernel integrateBodies<float> (BSD-3-Clause)
// Kernel code (with bodyBodyInteraction, computeBodyAccel, SharedMemory, softening
// constants) copied unchanged; vec3/vec4 traits from nbody/bodysystem.h. Host code is new;
// single device, no OpenGL. Parameters of upstream demo 0: dt = 0.016, softening = 0.1, damping = 1.
//
// NOTE on repeated launches: integrateBodies reads oldPos and writes newPos (separate
// buffers, so positions do not drift), but it updates vel IN PLACE (vel += a*dt). The
// work per launch is identical (no value-dependent branches), so timing is unaffected;
// verify() counts the launches k and checks vel = v0 + k*a*dt and newPos = oldPos + vel*dt.
// Build: nvcc -O3 -arch=sm_75 -Xptxas -v -I harness kernels/public/cs_nbody/k.cu -o build/kernels/cs_nbody
// Run:   build/kernels/cs_nbody --n N --block B   (N = number of bodies, multiple of 1024)
#include <cooperative_groups.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"

namespace cg = cooperative_groups;

// ---- begin upstream code (nbody/bodysystem.h lines 40-64) ----
template <typename T> struct vec3
{
    typedef float Type;
}; // dummy
template <> struct vec3<float>
{
    typedef float3 Type;
};
template <> struct vec3<double>
{
    typedef double3 Type;
};

template <typename T> struct vec4
{
    typedef float Type;
}; // dummy
template <> struct vec4<float>
{
    typedef float4 Type;
};
template <> struct vec4<double>
{
    typedef double4 Type;
};
// ---- end upstream code ----

// ---- begin upstream code (bodysystemcuda.cu lines 47-48, 60-87, 100-201) ----
__constant__ float  softeningSquared;
__constant__ double softeningSquared_fp64;

template <class T> struct SharedMemory
{
    __device__ inline operator T *()
    {
        extern __shared__ int __smem[];
        return (T *)__smem;
    }

    __device__ inline operator const T *() const
    {
        extern __shared__ int __smem[];
        return (T *)__smem;
    }
};

template <typename T> __device__ T rsqrt_T(T x) { return rsqrt(x); }

template <> __device__ float rsqrt_T<float>(float x) { return rsqrtf(x); }

template <> __device__ double rsqrt_T<double>(double x) { return rsqrt(x); }

// Macros to simplify shared memory addressing
#define SX(i) sharedPos[i + blockDim.x * threadIdx.y]
// This macro is only used when multithreadBodies is true (below)
#define SX_SUM(i, j) sharedPos[i + blockDim.x * j]

template <typename T> __device__ T getSofteningSquared() { return softeningSquared; }
template <> __device__ double      getSofteningSquared<double>() { return softeningSquared_fp64; }

template <typename T>
__device__ typename vec3<T>::Type
bodyBodyInteraction(typename vec3<T>::Type ai, typename vec4<T>::Type bi, typename vec4<T>::Type bj)
{
    typename vec3<T>::Type r;

    // r_ij  [3 FLOPS]
    r.x = bj.x - bi.x;
    r.y = bj.y - bi.y;
    r.z = bj.z - bi.z;

    // distSqr = dot(r_ij, r_ij) + EPS^2  [6 FLOPS]
    T distSqr = r.x * r.x + r.y * r.y + r.z * r.z;
    distSqr += getSofteningSquared<T>();

    // invDistCube =1/distSqr^(3/2)  [4 FLOPS (2 mul, 1 sqrt, 1 inv)]
    T invDist     = rsqrt_T(distSqr);
    T invDistCube = invDist * invDist * invDist;

    // s = m_j * invDistCube [1 FLOP]
    T s = bj.w * invDistCube;

    // a_i =  a_i + s * r_ij [6 FLOPS]
    ai.x += r.x * s;
    ai.y += r.y * s;
    ai.z += r.z * s;

    return ai;
}

template <typename T>
__device__ typename vec3<T>::Type
computeBodyAccel(typename vec4<T>::Type bodyPos, typename vec4<T>::Type *positions, int numTiles, cg::thread_block cta)
{
    typename vec4<T>::Type *sharedPos = SharedMemory<typename vec4<T>::Type>();

    typename vec3<T>::Type acc = {0.0f, 0.0f, 0.0f};

    for (int tile = 0; tile < numTiles; tile++) {
        sharedPos[threadIdx.x] = positions[tile * blockDim.x + threadIdx.x];

        cg::sync(cta);

// This is the "tile_calculation" from the GPUG3 article.
#pragma unroll 128

        for (unsigned int counter = 0; counter < blockDim.x; counter++) {
            acc = bodyBodyInteraction<T>(acc, bodyPos, sharedPos[counter]);
        }

        cg::sync(cta);
    }

    return acc;
}

template <typename T>
__global__ void integrateBodies(typename vec4<T>::Type *__restrict__ newPos,
                                typename vec4<T>::Type *__restrict__ oldPos,
                                typename vec4<T>::Type *vel,
                                unsigned int            deviceOffset,
                                unsigned int            deviceNumBodies,
                                float                   deltaTime,
                                float                   damping,
                                int                     numTiles)
{
    // Handle to thread block group
    cg::thread_block cta   = cg::this_thread_block();
    int              index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= deviceNumBodies) {
        return;
    }

    typename vec4<T>::Type position = oldPos[deviceOffset + index];

    typename vec3<T>::Type accel = computeBodyAccel<T>(position, oldPos, numTiles, cta);

    // acceleration = force / mass;
    // new velocity = old velocity + acceleration * deltaTime
    // note we factor out the body's mass from the equation, here and in
    // bodyBodyInteraction
    // (because they cancel out).  Thus here force == acceleration
    typename vec4<T>::Type velocity = vel[deviceOffset + index];

    velocity.x += accel.x * deltaTime;
    velocity.y += accel.y * deltaTime;
    velocity.z += accel.z * deltaTime;

    velocity.x *= damping;
    velocity.y *= damping;
    velocity.z *= damping;

    // new position = old position + velocity * deltaTime
    position.x += velocity.x * deltaTime;
    position.y += velocity.y * deltaTime;
    position.z += velocity.z * deltaTime;

    // store new position and velocity
    newPos[deviceOffset + index] = position;
    vel[deviceOffset + index]    = velocity;
}
// ---- end upstream code ----

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "cs_nbody", "number of bodies (multiple of 1024)");
  // integrateBodies returns early for index >= numBodies BEFORE cg::sync, and loads
  // positions[tile * blockDim.x + threadIdx.x] without a bound check, so n must be a
  // multiple of the block size; a multiple of 1024 works for every --block.
  if (a.n % 1024 != 0 || a.n > (1L << 22)) {
    fprintf(stderr, "cs_nbody: n must be a multiple of 1024 and <= 2^22\n");
    return 2;
  }
  const int n = (int)a.n;
  const int threads = a.block;
  const float deltaTime = 0.016f, damping = 1.0f, softening = 0.1f;  // upstream demoParams[0]
  const float softSq = softening * softening;
  const double softSq_d = (double)softSq;

  std::vector<float4> hPos(n), hVel(n), hNewPos(n), hVelOut(n);
  srand(12345);
  auto urand = []() { return 2.0f * (float)rand() / (float)RAND_MAX - 1.0f; };  // [-1, 1]
  for (int i = 0; i < n; i++) {
    hPos[i] = make_float4(urand(), urand(), urand(), 1.0f + 0.5f * urand());  // w = mass in [0.5, 1.5]
    hVel[i] = make_float4(urand(), urand(), urand(), 1.0f);  // vel.w unused by the kernel (kept)
  }
  float4 *d_oldPos, *d_newPos, *d_vel;
  CUDA_CHECK(cudaMalloc(&d_oldPos, n * sizeof(float4)));
  CUDA_CHECK(cudaMalloc(&d_newPos, n * sizeof(float4)));
  CUDA_CHECK(cudaMalloc(&d_vel, n * sizeof(float4)));
  CUDA_CHECK(cudaMemcpy(d_oldPos, hPos.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_vel, hVel.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_newPos, 0xff, n * sizeof(float4)));  // NaN until written
  CUDA_CHECK(cudaMemcpyToSymbol(softeningSquared, &softSq, sizeof(float)));
  CUDA_CHECK(cudaMemcpyToSymbol(softeningSquared_fp64, &softSq_d, sizeof(double)));

  // upstream integrateNbodySystem (one device): numBlocks = numTiles = ceil(n / blockSize),
  // sharedMemSize = blockSize * 4 * sizeof(T)
  const long blocks = n / threads;
  const int numTiles = n / threads;
  const size_t smem = (size_t)threads * 4 * sizeof(float);
  long launches = 0;  // vel is updated in place: verify needs the number of launches
  auto launch = [&](cudaStream_t s) {
    integrateBodies<float><<<blocks, threads, smem, s>>>(d_newPos, d_oldPos, d_vel, 0u, (unsigned int)n,
                                                         deltaTime, damping, numTiles);
    launches++;
  };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(hNewPos.data(), d_newPos, n * sizeof(float4), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hVelOut.data(), d_vel, n * sizeof(float4), cudaMemcpyDeviceToHost));
    const double k = (double)launches;
    const double eps = 6.0e-8;  // ~ float unit roundoff
    // Check a fixed sample of up to 512 bodies (all bodies if n <= 512); O(512 n) on the CPU.
    const int nsample = n < 512 ? n : 512;
    for (int si = 0; si < nsample; si++) {
      const int i = (int)((long)si * n / nsample);
      const float4 pi = hPos[i];
      double acc[3] = {0, 0, 0}, mag[3] = {0, 0, 0};
      for (int j = 0; j < n; j++) {
        const float4 pj = hPos[j];
        double r[3] = {(double)pj.x - pi.x, (double)pj.y - pi.y, (double)pj.z - pi.z};
        double d2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + softSq_d;
        double inv = 1.0 / sqrt(d2);
        double s = pj.w * inv * inv * inv;
        for (int c = 0; c < 3; c++) { acc[c] += r[c] * s; mag[c] += fabs(r[c] * s); }
      }
      const double v0[3] = {hVel[i].x, hVel[i].y, hVel[i].z};
      const double vg[3] = {hVelOut[i].x, hVelOut[i].y, hVelOut[i].z};
      const double p0[3] = {pi.x, pi.y, pi.z};
      const double pg[3] = {hNewPos[i].x, hNewPos[i].y, hNewPos[i].z};
      for (int c = 0; c < 3; c++) {
        // damping = 1: after k launches vel = v0 + k * a * dt. Tolerance: float accel error
        // (rsqrtf + n-term float sum) <= 1e-3 * sum|terms| (typical ~sqrt(n)*eps), plus one
        // rounding of |vel| per launch. A missing tile would be off by ~blockDim/n * sum|terms|.
        const double want_v = v0[c] + k * acc[c] * deltaTime;
        const double tol_v = k * deltaTime * (1e-3 * mag[c] + 1e-6) +
                             2.0 * k * eps * (fabs(v0[c]) + k * mag[c] * deltaTime) + 1e-6;
        if (!(fabs(vg[c] - want_v) <= tol_v)) {
          fprintf(stderr, "body %d vel[%d]: got %.7g want %.7g (k=%ld)\n", i, c, vg[c], want_v, launches);
          return false;
        }
        // position = oldPos + vel * dt, computed from the GPU's own velocity
        const double want_p = p0[c] + vg[c] * deltaTime;
        if (!(fabs(pg[c] - want_p) <= 4.0 * eps * (fabs(p0[c]) + fabs(vg[c] * deltaTime)) + 1e-7)) {
          fprintf(stderr, "body %d pos[%d]: got %.7g want %.7g\n", i, c, pg[c], want_p);
          return false;
        }
      }
      if (hNewPos[i].w != pi.w || hVelOut[i].w != hVel[i].w) return false;  // mass / vel.w carried through
    }
    return true;
  };
  char extra[64];
  snprintf(extra, sizeof extra, "\"num_tiles\": %d", numTiles);
  int rc = bench::run("cs_nbody", a, blocks, launch, verify, extra);
  cudaFree(d_oldPos); cudaFree(d_newPos); cudaFree(d_vel);
  return rc;
}
