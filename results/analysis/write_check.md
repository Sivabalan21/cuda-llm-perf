# ncu DRAM writes vs data size

## Exact written bytes (block 256)

| kernel | written (MiB) | written / L2 | ncu writes / exact |
|---|---|---|---|
| vec_div | 0.25 | 0.05 | 0.027 |
| vec_div | 1.00 | 0.18 | 0.170 |
| vec_div | 4.00 | 0.73 | 0.755 |
| vec_div | 16.00 | 2.91 | 0.942 |
| vec_div | 64.00 | 11.64 | 0.990 |
| vec_div | 256.00 | 46.55 | 0.998 |
| vec_mul | 0.25 | 0.05 | 0.026 |
| vec_mul | 1.00 | 0.18 | 0.180 |
| vec_mul | 4.00 | 0.73 | 0.748 |
| vec_mul | 16.00 | 2.91 | 0.940 |
| vec_mul | 64.00 | 11.64 | 0.989 |
| vec_mul | 256.00 | 46.55 | 0.998 |
| hb_silu | 0.50 | 0.09 | 0.044 |
| hb_silu | 1.50 | 0.27 | 0.249 |
| hb_silu | 4.50 | 0.82 | 0.694 |
| hb_silu | 13.50 | 2.45 | 0.900 |
| hb_silu | 40.50 | 7.36 | 0.967 |
| hb_silu | 128.00 | 23.27 | 0.990 |
| transpose_tiled | 0.25 | 0.05 | 0.017 |
| transpose_tiled | 1.00 | 0.18 | 0.122 |
| transpose_tiled | 4.00 | 0.73 | 0.699 |
| transpose_tiled | 16.00 | 2.91 | 0.925 |
| transpose_tiled | 64.00 | 11.64 | 0.982 |
| transpose_tiled | 256.00 | 46.55 | 0.995 |

## LLM formula vs ncu, by LLM written bytes / L2

| model | bin | rows | median log10(LLM/ncu) | median abs log10 | within 2x |
|---|---|---|---|---|---|
| gemini-3.1-pro-think | (0.0, 0.01] | 251 | -2.004 | 2.004 | 0.02 |
| gemini-3.1-pro-think | (0.01, 0.1] | 259 | +1.329 | 1.382 | 0.02 |
| gemini-3.1-pro-think | (0.1, 0.5] | 254 | +0.513 | 0.524 | 0.20 |
| gemini-3.1-pro-think | (0.5, 1.0] | 134 | +0.124 | 0.128 | 0.97 |
| gemini-3.1-pro-think | (1.0, 2.0] | 86 | +0.053 | 0.063 | 1.00 |
| gemini-3.1-pro-think | (2.0, inf] | 501 | +0.004 | 0.007 | 0.97 |
| gemini-3.5-flash-lite-think | (0.0, 0.01] | 251 | -2.003 | 2.003 | 0.02 |
| gemini-3.5-flash-lite-think | (0.01, 0.1] | 259 | +1.318 | 1.381 | 0.02 |
| gemini-3.5-flash-lite-think | (0.1, 0.5] | 254 | +0.513 | 0.524 | 0.20 |
| gemini-3.5-flash-lite-think | (0.5, 1.0] | 129 | +0.125 | 0.128 | 0.97 |
| gemini-3.5-flash-lite-think | (1.0, 2.0] | 91 | +0.057 | 0.065 | 1.00 |
| gemini-3.5-flash-lite-think | (2.0, inf] | 501 | +0.004 | 0.007 | 0.97 |
| gemini-3.1-flash-lite-think | (0.0, 0.01] | 237 | -1.993 | 1.993 | 0.03 |
| gemini-3.1-flash-lite-think | (0.01, 0.1] | 267 | +1.311 | 1.381 | 0.02 |
| gemini-3.1-flash-lite-think | (0.1, 0.5] | 258 | +0.491 | 0.523 | 0.22 |
| gemini-3.1-flash-lite-think | (0.5, 1.0] | 130 | +0.125 | 0.128 | 0.96 |
| gemini-3.1-flash-lite-think | (1.0, 2.0] | 92 | +0.058 | 0.065 | 0.99 |
| gemini-3.1-flash-lite-think | (2.0, inf] | 501 | +0.004 | 0.007 | 0.97 |
| gemma-4-31b | (0.0, 0.01] | 251 | -2.000 | 2.000 | 0.02 |
| gemma-4-31b | (0.01, 0.1] | 259 | +1.329 | 1.382 | 0.02 |
| gemma-4-31b | (0.1, 0.5] | 254 | +0.513 | 0.524 | 0.20 |
| gemma-4-31b | (0.5, 1.0] | 129 | +0.125 | 0.128 | 0.97 |
| gemma-4-31b | (1.0, 2.0] | 91 | +0.057 | 0.065 | 1.00 |
| gemma-4-31b | (2.0, inf] | 501 | +0.004 | 0.007 | 0.97 |
