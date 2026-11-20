// Jacobi solver for Ax = b using CUDA
// Usage: ./solve inputfile.txt [num_blocks threads_per_block]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <thread>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t e_ = (call);                                                \
        if (e_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), \
                    __FILE__, __LINE__);                                        \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// parse the next number in the buffer, returns false if none left
static inline bool parse_number(const char *&p, const char *end, float &out)
{
    while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
    if (p >= end) return false;

    bool neg = false;
    if (*p == '-') { neg = true; p++; }
    else if (*p == '+') { p++; }

    double val = 0.0;
    while (p < end && *p >= '0' && *p <= '9') val = val * 10.0 + (*p++ - '0');

    if (p < end && *p == '.') {
        p++;
        double scale = 0.1;
        while (p < end && *p >= '0' && *p <= '9') { val += (*p++ - '0') * scale; scale *= 0.1; }
    }

    if (p < end && (*p == 'e' || *p == 'E')) {
        p++;
        bool eneg = false;
        if (p < end && *p == '-') { eneg = true; p++; }
        else if (p < end && *p == '+') { p++; }
        int ex = 0;
        while (p < end && *p >= '0' && *p <= '9') ex = ex * 10 + (*p++ - '0');
        val *= pow(10.0, eneg ? -ex : ex);
    }

    out = (float)(neg ? -val : val);
    return true;
}

static inline float next_number(const char *&p, const char *end)
{
    float v;
    if (!parse_number(p, end, v)) {
        printf("Unexpected end of input file\n");
        exit(1);
    }
    return v;
}

struct Problem {
    int    n;
    float  err;
    float *A;     // n*n row-major, diagonal set to 0
    float *diag;  // a_ii
    float *b;
    float *x;
    float *offsum; // sum of |a_ij| for j != i
};

// parse one equation: n coefficients and the constant
static bool parse_row(const char *&p, const char *end, Problem &P, int i)
{
    int n = P.n;
    float *row = P.A + (size_t)i * n;
    float sum = 0.0f, v;
    for (int j = 0; j < n; j++) {
        if (!parse_number(p, end, v)) return false;
        if (j == i) { P.diag[i] = v; row[j] = 0.0f; }
        else        { row[j] = v; sum += fabsf(v); }
    }
    if (!parse_number(p, end, v)) return false;
    P.b[i] = v;
    P.offsum[i] = sum;
    return true;
}

// parse rows [r0, r1), each row on its own line
static void parse_rows(const std::vector<const char *> &line_start, const char *end,
                       Problem &P, int r0, int r1, bool *bad)
{
    for (int i = r0; i < r1; i++) {
        const char *p = line_start[i];
        const char *line_end = (i + 1 < P.n) ? line_start[i + 1] : end;
        if (!parse_row(p, line_end, P, i)) { *bad = true; return; }
    }
}

// read the input file (rows are parsed in parallel)
static void read_input(const char *fname, Problem &P)
{
    FILE *fp = fopen(fname, "rb");
    if (!fp) { printf("Cannot open file %s\n", fname); exit(1); }

    fseek(fp, 0, SEEK_END);
    long size = ftell(fp);
    fseek(fp, 0, SEEK_SET);

    char *buf = (char *)malloc(size + 1);
    if (!buf) { printf("Cannot allocate input buffer\n"); exit(1); }
    if (fread(buf, 1, size, fp) != (size_t)size) { printf("Cannot read file %s\n", fname); exit(1); }
    buf[size] = '\0';
    fclose(fp);

    const char *p = buf, *end = buf + size;

    int n = (int)next_number(p, end);
    P.n   = n;
    P.err = next_number(p, end);

    P.A      = (float *)malloc((size_t)n * n * sizeof(float));
    P.diag   = (float *)malloc(n * sizeof(float));
    P.b      = (float *)malloc(n * sizeof(float));
    P.x      = (float *)malloc(n * sizeof(float));
    P.offsum = (float *)malloc(n * sizeof(float));
    if (!P.A || !P.diag || !P.b || !P.x || !P.offsum) { printf("Cannot allocate memory!\n"); exit(1); }

    for (int i = 0; i < n; i++) P.x[i] = next_number(p, end);

    // find where each equation starts (one equation per line)
    std::vector<const char *> line_start;
    line_start.reserve(n);
    const char *q = p;
    while (q < end && (int)line_start.size() < n) {
        while (q < end && (*q == ' ' || *q == '\n' || *q == '\r' || *q == '\t')) q++;
        if (q >= end) break;
        line_start.push_back(q);
        const char *nl = (const char *)memchr(q, '\n', end - q);
        q = nl ? nl + 1 : end;
    }

    bool parallel_ok = ((int)line_start.size() == n);
    if (parallel_ok) {
        int nthreads = (int)std::thread::hardware_concurrency();
        if (nthreads < 1) nthreads = 1;
        if (nthreads > 32) nthreads = 32;
        if (nthreads > n) nthreads = n;

        std::vector<std::thread> workers;
        bool bad = false;
        for (int t = 0; t < nthreads; t++) {
            int r0 = (int)((long long)n * t / nthreads);
            int r1 = (int)((long long)n * (t + 1) / nthreads);
            workers.push_back(std::thread(parse_rows, std::cref(line_start), end,
                                          std::ref(P), r0, r1, &bad));
        }
        for (auto &w : workers) w.join();
        if (bad) parallel_ok = false;
    }
    if (!parallel_ok) {
        // equations are not one per line, parse sequentially
        for (int i = 0; i < n; i++)
            if (!parse_row(p, end, P, i)) { printf("Unexpected end of input file\n"); exit(1); }
    }

    free(buf);
}

// same convergence check as the reference program
static void check_matrix(const Problem &P)
{
    int dominant_rows = 0;
    for (int i = 0; i < P.n; i++) {
        float aii = fabsf(P.diag[i]);
        float sum = P.offsum[i];
        if (sum > aii) {
            printf("The matrix will not converge.\n");
            printf("aii = %f  sum = %f\n", aii, sum);
            exit(1);
        }
        if (aii > sum) dominant_rows++;
    }
    if (dominant_rows == 0) {
        printf("The matrix will not converge...\n");
        exit(1);
    }
}

// one Jacobi iteration, one warp per row
__global__ void jacobi_iteration(const float *__restrict__ A,
                                 const float *__restrict__ diag,
                                 const float *__restrict__ b,
                                 const float *__restrict__ x_old,
                                 float *__restrict__ x_new,
                                 int n, float err, int *not_done)
{
    const int lane        = threadIdx.x & 31;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int warps_total = (gridDim.x * blockDim.x) >> 5;

    for (int row = warp_global; row < n; row += warps_total) {
        const float *Arow = A + (size_t)row * n;

        float sum = 0.0f;
        for (int j = lane; j < n; j += 32)
            sum += Arow[j] * x_old[j];

        // warp reduction
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, offset);

        if (lane == 0) {
            float xn = (b[row] - sum) / diag[row];
            x_new[row] = xn;
            float rel = fabsf((xn - x_old[row]) / xn);
            if (rel > err) *not_done = 1;
        }
    }
}

typedef std::chrono::high_resolution_clock::time_point TimePoint;
static TimePoint now() { return std::chrono::high_resolution_clock::now(); }
static double ms(TimePoint a, TimePoint b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}

int main(int argc, char *argv[])
{
    if (argc != 2 && argc != 4) {
        printf("Usage: %s filename [num_blocks threads_per_block]\n", argv[0]);
        exit(1);
    }
    bool timing = getenv("SOLVE_TIMING") != NULL;
    TimePoint t0 = now();

    // start up the GPU while the file is being read
    std::thread gpu_init([] { cudaFree(0); });

    Problem P;
    read_input(argv[1], P);
    check_matrix(P);
    const int n = P.n;
    TimePoint t1 = now();

    gpu_init.join();
    TimePoint t1b = now();

    // launch configuration
    int threads = 256;
    int blocks  = (int)(((long long)n * 32 + threads - 1) / threads);
    if (argc == 4) {
        blocks  = atoi(argv[2]);
        threads = atoi(argv[3]);
    }
    if (threads < 32 || threads > 1024 || threads % 32 != 0 || blocks < 1) {
        printf("threads_per_block must be a multiple of 32 in [32, 1024]; blocks >= 1\n");
        exit(1);
    }

    // copy data to the GPU
    size_t nn = (size_t)n * n;
    float *d_A, *d_diag, *d_b, *d_x[2];
    int   *d_not_done;
    CUDA_CHECK(cudaMalloc(&d_A, nn * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_diag, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x[0], n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x[1], n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_not_done, sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_A, P.A, nn * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_diag, P.diag, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, P.b, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x[0], P.x, n * sizeof(float), cudaMemcpyHostToDevice));
    TimePoint t2 = now();

    // iterate until all errors are within the limit
    int iterations = 0;
    int cur = 0;
    int h_not_done;
    do {
        CUDA_CHECK(cudaMemsetAsync(d_not_done, 0, sizeof(int)));
        jacobi_iteration<<<blocks, threads>>>(d_A, d_diag, d_b, d_x[cur], d_x[1 - cur],
                                              n, P.err, d_not_done);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(&h_not_done, d_not_done, sizeof(int), cudaMemcpyDeviceToHost));
        cur = 1 - cur;  // swap old and new
        iterations++;
    } while (h_not_done);

    CUDA_CHECK(cudaMemcpy(P.x, d_x[cur], n * sizeof(float), cudaMemcpyDeviceToHost));
    TimePoint t3 = now();

    // write the solution
    char outname[64];
    sprintf(outname, "%d.sol", n);
    FILE *fp = fopen(outname, "w");
    if (!fp) { printf("Cannot create the file %s\n", outname); exit(1); }
    for (int i = 0; i < n; i++) fprintf(fp, "%f\n", P.x[i]);
    fclose(fp);

    printf("total number of iterations: %d\n", iterations);
    TimePoint t4 = now();

    if (timing) {
        fprintf(stderr, "config: %d blocks x %d threads, %u cpu threads\n",
                blocks, threads, std::thread::hardware_concurrency());
        fprintf(stderr, "read+parse: %.2f ms | wait gpu init: %.2f ms | alloc+H2D: %.2f ms | "
                        "iterate: %.2f ms | write: %.2f ms | total: %.2f ms\n",
                ms(t0, t1), ms(t1, t1b), ms(t1b, t2), ms(t2, t3), ms(t3, t4), ms(t0, t4));
    }

    cudaFree(d_A); cudaFree(d_diag); cudaFree(d_b);
    cudaFree(d_x[0]); cudaFree(d_x[1]); cudaFree(d_not_done);
    free(P.A); free(P.diag); free(P.b); free(P.x); free(P.offsum);
    return 0;
}
