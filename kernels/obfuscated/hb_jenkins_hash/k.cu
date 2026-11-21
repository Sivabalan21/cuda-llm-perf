#include <cstring>
#include <vector>

#include "bench_util.cuh"   // timing harness (see above)

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

namespace v1 {

struct v2 {
  uint64_t s;
  explicit v2(uint64_t v3) : s(v3) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  uint32_t v4() { return (uint32_t)(next() >> 32); }

  float v5() { return (float)(next() >> 40) * (1.0f / 16777216.0f); }

  float v5(float lo, float hi) { return lo + (hi - lo) * v5(); }
  double v6() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }

  uint64_t v7(uint64_t n) { return next() % n; }
};

inline dim3 v8(int v9) {
  switch (v9) {
    case 64: return dim3(8, 8);
    case 128: return dim3(16, 8);
    case 256: return dim3(16, 16);
    case 512: return dim3(32, 16);
    case 1024: return dim3(32, 32);
    default: return dim3(0, 0);
  }
}

inline void v10(const char* name, int block, const int* v11, int n) {
  for (int i = 0; i < n; i++)
    if (v11[i] == block) return;
  fprintf(stderr, "%s: --txt %d txt txt; txt:", name, block);
  for (int i = 0; i < n; i++) fprintf(stderr, " %d", v11[i]);
  fprintf(stderr, "\n");
  std::exit(2);
}

inline void v12(const char* name, int block) {
  static const int k[] = {64, 128, 256, 512, 1024};
  v10(name, block, k, 5);
}

inline void v13(bool v14, const char* name, const char* v15) {
  if (!v14) {
    fprintf(stderr, "%s: %s\n", name, v15);
    std::exit(2);
  }
}

}

#define v16(x,k) (((x)<<(k)) | ((x)>>(32-(k))))

#define v17(a,b,v18) \
{ \
  a -= v18;  a ^= v16(v18, 4);  v18 += b; \
  b -= a;  b ^= v16(a, 6);  a += v18; \
  v18 -= b;  v18 ^= v16(b, 8);  b += a; \
  a -= v18;  a ^= v16(v18,16);  v18 += b; \
  b -= a;  b ^= v16(a,19);  a += v18; \
  v18 -= b;  v18 ^= v16(b, 4);  b += a; \
}

#define v19(a,b,v18) \
{ \
  v18 ^= b; v18 -= v16(b,14); \
  a ^= v18; a -= v16(v18,11); \
  b ^= a; b -= v16(a,25); \
  v18 ^= b; v18 -= v16(b,16); \
  a ^= v18; a -= v16(v18,4);  \
  b ^= a; b -= v16(a,14); \
  v18 ^= b; v18 -= v16(b,24); \
}

__device__ __host__
unsigned int v20(unsigned int a,
    unsigned int b,
    unsigned int v18,
    unsigned int v21,
    unsigned int v22,
    unsigned int v23,
    unsigned int v24 )
{
  switch(v24)
  {
    case 12: v18+=v23; b+=v22; a+=v21; break;
    case 11: v18+=v23&0xffffff; b+=v22; a+=v21; break;
    case 10: v18+=v23&0xffff; b+=v22; a+=v21; break;
    case 9 : v18+=v23&0xff; b+=v22; a+=v21; break;
    case 8 : b+=v22; a+=v21; break;
    case 7 : b+=v22&0xffffff; a+=v21; break;
    case 6 : b+=v22&0xffff; a+=v21; break;
    case 5 : b+=v22&0xff; a+=v21; break;
    case 4 : a+=v21; break;
    case 3 : a+=v21&0xffffff; break;
    case 2 : a+=v21&0xffff; break;
    case 1 : a+=v21&0xff; break;
    case 0 : return v18;
  }

  v19(a,b,v18);
  return v18;
}

unsigned int v25( const void *v26, size_t v24, unsigned int v27)
{
  unsigned int a,b,v18;

  a = b = v18 = 0xdeadbeef + ((unsigned int)v24) + v27;

  const unsigned int *k = (const unsigned int *)v26;

  while (v24 > 12)
  {
    a += k[0];
    b += k[1];
    v18 += k[2];
    v17(a,b,v18);
    v24 -= 12;
    k += 3;
  }

  switch(v24)
  {
    case 12: v18+=k[2]; b+=k[1]; a+=k[0]; break;
    case 11: v18+=k[2]&0xffffff; b+=k[1]; a+=k[0]; break;
    case 10: v18+=k[2]&0xffff; b+=k[1]; a+=k[0]; break;
    case 9 : v18+=k[2]&0xff; b+=k[1]; a+=k[0]; break;
    case 8 : b+=k[1]; a+=k[0]; break;
    case 7 : b+=k[1]&0xffffff; a+=k[0]; break;
    case 6 : b+=k[1]&0xffff; a+=k[0]; break;
    case 5 : b+=k[1]&0xff; a+=k[0]; break;
    case 4 : a+=k[0]; break;
    case 3 : a+=k[0]&0xffffff; break;
    case 2 : a+=k[0]&0xffff; break;
    case 1 : a+=k[0]&0xff; break;
    case 0 : return v18;
  }

  v19(a,b,v18);
  return v18;
}

__global__ void v28(
    const unsigned int *__restrict__ v29,
    const unsigned int *__restrict__ v30,
    const unsigned int *__restrict__ v31,
    unsigned int *__restrict__ out,
    const int v32 )
{
  int v33 = blockDim.x*blockIdx.x+threadIdx.x;
  if (v33 >= v32) return;
  unsigned int v24 = v29[v33];
  const unsigned int v27 = v30[v33];
  auto k = (const uint3*) (v31+v33*16);

  unsigned int a,b,v18;
  a = b = v18 = 0xdeadbeef + v24 + v27;

  uint3 v;
  while (v24 > 12) {
    v = *k++;
    a += v.x;
    b += v.y;
    v18 += v.z;
    v17(a,b,v18);
    v24 -= 12;
  }
  v = *k;

  out[v33] = v20(a, b, v18, v.x, v.y, v.z, v24);
}

int main(int argc, char** argv) {
  bench::Args a = bench::parse(argc, argv, "prog", "see the prompt");
  v1::v12("prog", a.block);
  v1::v13(a.n <= (1L << 26), "prog", "n txt be <= 2^26 (id*16 txt in txt)");
  const int v32 = (int)a.n;

  std::vector<unsigned int> v31((size_t)v32 * 16), v34(v32), v30(v32), out(v32);
  v1::v2 v35(2);
  for (size_t i = 0; i < v31.size(); i++) v31[i] = v35.v4();
  for (int i = 0; i < v32; i++) {
    v34[i] = (unsigned int)v35.v7(61);
    v30[i] = i % 2;
  }

  unsigned int *v36, *v37, *v38, *v39;
  CUDA_CHECK(cudaMalloc(&v36, sizeof(unsigned int) * v31.size()));
  CUDA_CHECK(cudaMalloc(&v37, sizeof(unsigned int) * v32));
  CUDA_CHECK(cudaMalloc(&v38, sizeof(unsigned int) * v32));
  CUDA_CHECK(cudaMalloc(&v39, sizeof(unsigned int) * v32));
  CUDA_CHECK(cudaMemcpy(v36, v31.data(), sizeof(unsigned int) * v31.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v37, v34.data(), sizeof(unsigned int) * v32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(v38, v30.data(), sizeof(unsigned int) * v32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(v39, 0, sizeof(unsigned int) * v32));

  const long grid = ((long)v32 + a.block - 1) / a.block;
  auto launch = [&](cudaStream_t s) {
    v28<<<grid, a.block, 0, s>>>(v37, v38, v36, v39, v32);
  };

  auto verify = [&]() {
    CUDA_CHECK(cudaMemcpy(out.data(), v39, sizeof(unsigned int) * v32, cudaMemcpyDeviceToHost));
    for (int i = 0; i < v32; i++)
      if (out[i] != v25(&v31[(size_t)i * 16], v34[i], v30[i])) return false;
    return true;
  };
  int v40 = bench::run("prog", a, grid, launch, verify);
  cudaFree(v36); cudaFree(v37); cudaFree(v38); cudaFree(v39);
  return v40;
}

#undef v16
#undef v17
#undef v19
