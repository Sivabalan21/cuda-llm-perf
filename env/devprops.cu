// Print the properties of the current CUDA device as one JSON object.
// Build: nvcc -O3 -arch=sm_75 env/devprops.cu -o build/devprops
// Used by env/record_env.py to fill data/hw_spec.json.
#include <cstdio>
#include <cuda_runtime.h>

int main() {
  int dev = 0, rt = 0, drv = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { fprintf(stderr, "no CUDA device\n"); return 1; }
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, dev);
  cudaRuntimeGetVersion(&rt);
  cudaDriverGetVersion(&drv);
  int clk = 0, mclk = 0;
  cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, dev);
  cudaDeviceGetAttribute(&mclk, cudaDevAttrMemoryClockRate, dev);
  // DDR: 2 transfers per memory clock.
  double peak_bw_gbs = 2.0 * mclk * 1e3 * (p.memoryBusWidth / 8.0) / 1e9;
  printf("{\"name\": \"%s\", \"compute_capability\": \"%d.%d\", \"sm_count\": %d, "
         "\"l2_bytes\": %d, \"global_mem_bytes\": %zu, \"smem_per_block_bytes\": %zu, "
         "\"smem_per_block_optin_bytes\": %zu, \"smem_per_sm_bytes\": %zu, "
         "\"regs_per_sm\": %d, \"regs_per_block\": %d, \"max_threads_per_sm\": %d, "
         "\"max_threads_per_block\": %d, \"max_blocks_per_sm\": %d, \"warp_size\": %d, "
         "\"sm_clock_khz\": %d, \"mem_clock_khz\": %d, \"mem_bus_width_bits\": %d, "
         "\"theoretical_dram_bw_gbs\": %.1f, \"cuda_runtime_version\": %d, "
         "\"cuda_driver_api_version\": %d, \"pci_bus_id\": %d}\n",
         p.name, p.major, p.minor, p.multiProcessorCount, p.l2CacheSize, p.totalGlobalMem,
         p.sharedMemPerBlock, p.sharedMemPerBlockOptin, p.sharedMemPerMultiprocessor,
         p.regsPerMultiprocessor, p.regsPerBlock, p.maxThreadsPerMultiProcessor,
         p.maxThreadsPerBlock, p.maxBlocksPerMultiProcessor, p.warpSize, clk, mclk,
         p.memoryBusWidth, peak_bw_gbs, rt, drv, p.pciBusID);
  return 0;
}
