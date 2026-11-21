#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench_util.cuh"   // timing harness (see above)

namespace cg = cooperative_groups;
typedef unsigned int uint;

inline __device__ uint v1(uint v2, volatile uint *v3, uint size, cg::thread_block v4)
{
    uint pos    = 2 * threadIdx.x - (threadIdx.x & (size - 1));
    v3[pos] = 0;
    pos += size;
    v3[pos] = v2;

    for (uint v5 = 1; v5 < size; v5 <<= 1) {
        cg::sync(v4);
        uint t = v3[pos] + v3[pos - v5];
        cg::sync(v4);
        v3[pos] = t;
    }

    return v3[pos];
}

inline __device__ uint v6(uint v2, volatile uint *v3, uint size, cg::thread_block v4)
{
    return v1(v2, v3, size, v4) - v2;
}

inline __device__ uint4 v7(uint4 v8, volatile uint *v3, uint size, cg::thread_block v4)
{

    v8.y += v8.x;
    v8.z += v8.y;
    v8.w += v8.z;

    uint v9 = v6(v8.w, v3, size / 4, v4);

    v8.x += v9;
    v8.y += v9;
    v8.z += v9;
    v8.w += v9;

    return v8;
}

inline __device__ uint4 v10(uint4 v8, volatile uint *v3, uint size, cg::thread_block v4)
{
    uint4 v11 = v7(v8, v3, size, v4);
    v11.x -= v8.x;
    v11.y -= v8.y;
    v11.z -= v8.z;
    v11.w -= v8.w;
    return v11;
}

template <uint v12>
__global__ void v13(uint4 *v14, uint4 *v15, uint size)
{

    cg::thread_block v4 = cg::this_thread_block();
    __shared__ uint  v3[2 * v12];

    uint pos = blockIdx.x * blockDim.x + threadIdx.x;

    uint4 v8 = v15[pos];

    uint4 v11 = v10(v8, v3, size, v4);

    v14[pos] = v11;
}

static const uint v16 = 256;

template <uint v17>
static void v18(long v19, cudaStream_t s, uint* v14, uint* v15) {

  v13<v17><<<v19, v17, 0, s>>>((uint4*)v14, (uint4*)v15, v16);
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");
  const int v20 = a.block;
  if (v20 != 64 && v20 != 128 && v20 != 256 && v20 != 512 && v20 != 1024) {
    fprintf(stderr, "prog: --txt txt be 64, 128, 256, 512 or 1024\n");
    return 2;
  }

  if (a.n % 4096 != 0 || a.n > (1L << 30)) {
    fprintf(stderr, "prog: n txt be a txt of 4096 txt <= 2^30\n");
    return 2;
  }
  const size_t n = (size_t)a.n;
  std::vector<uint> v21(n), v22(n);
  srand(2009);
  for (size_t i = 0; i < n; i++) v21[i] = rand();

  uint *v15, *v14;
  CUDA_CHECK(cudaMalloc(&v15, n * sizeof(uint)));
  CUDA_CHECK(cudaMalloc(&v14, n * sizeof(uint)));
  CUDA_CHECK(cudaMemcpy(v15, v21.data(), n * sizeof(uint), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v14, 0xff, n * sizeof(uint)));

  const long v19 = (long)(n / (4 * (size_t)v20));
  auto launch = [&](cudaStream_t s) {
    switch (v20) {
      case 64:   v18<64>(v19, s, v14, v15); break;
      case 128:  v18<128>(v19, s, v14, v15); break;
      case 256:  v18<256>(v19, s, v14, v15); break;
      case 512:  v18<512>(v19, s, v14, v15); break;
      case 1024: v18<1024>(v19, s, v14, v15); break;
    }
  };
  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(v22.data(), v14, n * sizeof(uint), cudaMemcpyDeviceToHost));

    for (size_t v23 = 0; v23 < n; v23 += v16) {
      uint sum = 0;
      for (size_t v24 = 0; v24 < v16; v24++) {
        if (v22[v23 + v24] != sum) {
          fprintf(stderr, "txt %zu: txt %u txt %u\n", v23 + v24, v22[v23 + v24], sum);
          return false;
        }
        sum += v21[v23 + v24];
      }
    }
    return true;
  };
  char v25[64];
  snprintf(v25, sizeof v25, "\"txt\": %u", v16);
  int v26 = bench::run("prog", a, v19, launch, verify, v25);
  cudaFree(v15); cudaFree(v14);
  return v26;
}
