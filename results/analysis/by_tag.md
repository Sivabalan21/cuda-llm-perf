Median |log10 error| on the headline rows.

### access_pattern

| access_pattern | kernels | B2 calibrated roofline (ncu) | B4 XGBoost + ncu | 3.1 Pro few-shot | 3.1 Pro hybrid H2 calibrated | 3.5 Flash-Lite few-shot | 3.5 Flash-Lite hybrid H2 calibrated | Gemma 4 31B zero-shot |
|---|---|---|---|---|---|---|---|---|
| coalesced | 30 | 0.098 | 0.152 | 0.135 | 0.135 | 0.132 | 0.155 | 0.205 |
| irregular | 4 | 0.142 | 0.383 | 0.448 | 0.372 | 0.248 | 0.455 | 0.709 |
| random | 1 | 0.300 | 0.460 | 0.621 | 0.527 | 0.216 | 0.265 | 0.331 |
| scattered | 1 | 0.491 | 0.698 | 0.812 | 0.510 | 0.290 | 1.069 | 0.347 |
| strided | 5 | 0.160 | 0.195 | 0.145 | 0.206 | 0.231 | 0.331 | 0.355 |
| tiled_shared | 10 | 0.174 | 0.117 | 0.237 | 0.132 | 0.214 | 0.209 | 0.251 |

### uses_shared

| uses_shared | kernels | B2 calibrated roofline (ncu) | B4 XGBoost + ncu | 3.1 Pro few-shot | 3.1 Pro hybrid H2 calibrated | 3.5 Flash-Lite few-shot | 3.5 Flash-Lite hybrid H2 calibrated | Gemma 4 31B zero-shot |
|---|---|---|---|---|---|---|---|---|
| False | 31 | 0.132 | 0.182 | 0.161 | 0.164 | 0.202 | 0.186 | 0.251 |
| True | 20 | 0.139 | 0.121 | 0.248 | 0.155 | 0.173 | 0.241 | 0.292 |

### uses_atomics

| uses_atomics | kernels | B2 calibrated roofline (ncu) | B4 XGBoost + ncu | 3.1 Pro few-shot | 3.1 Pro hybrid H2 calibrated | 3.5 Flash-Lite few-shot | 3.5 Flash-Lite hybrid H2 calibrated | Gemma 4 31B zero-shot |
|---|---|---|---|---|---|---|---|---|
| global | 3 | 0.407 | 0.615 | 0.610 | 0.437 | 0.596 | 0.525 | 0.426 |
| none | 46 | 0.115 | 0.151 | 0.159 | 0.142 | 0.177 | 0.183 | 0.243 |
| shared | 2 | 0.191 | 0.321 | 0.506 | 0.283 | 0.123 | 0.389 | 0.521 |

### precision

| precision | kernels | B2 calibrated roofline (ncu) | B4 XGBoost + ncu | 3.1 Pro few-shot | 3.1 Pro hybrid H2 calibrated | 3.5 Flash-Lite few-shot | 3.5 Flash-Lite hybrid H2 calibrated | Gemma 4 31B zero-shot |
|---|---|---|---|---|---|---|---|---|
| fp32 | 32 | 0.116 | 0.171 | 0.126 | 0.140 | 0.176 | 0.170 | 0.211 |
| fp64 | 2 | 0.200 | 0.050 | 0.278 | 0.156 | 0.321 | 0.110 | 0.246 |
| int | 15 | 0.155 | 0.146 | 0.300 | 0.184 | 0.193 | 0.262 | 0.350 |
| mixed | 2 | 0.273 | 0.220 | 0.443 | 0.501 | 0.163 | 0.436 | 0.377 |

### divergence

| divergence | kernels | B2 calibrated roofline (ncu) | B4 XGBoost + ncu | 3.1 Pro few-shot | 3.1 Pro hybrid H2 calibrated | 3.5 Flash-Lite few-shot | 3.5 Flash-Lite hybrid H2 calibrated | Gemma 4 31B zero-shot |
|---|---|---|---|---|---|---|---|---|
| high | 5 | 0.240 | 0.101 | 0.161 | 0.240 | 0.275 | 0.350 | 0.253 |
| low | 20 | 0.111 | 0.109 | 0.199 | 0.160 | 0.168 | 0.216 | 0.263 |
| moderate | 5 | 0.129 | 0.212 | 0.286 | 0.233 | 0.207 | 0.331 | 0.381 |
| none | 21 | 0.135 | 0.201 | 0.129 | 0.122 | 0.183 | 0.119 | 0.234 |

### origin_group

| origin_group | kernels | B2 calibrated roofline (ncu) | B4 XGBoost + ncu | 3.1 Pro few-shot | 3.1 Pro hybrid H2 calibrated | 3.5 Flash-Lite few-shot | 3.5 Flash-Lite hybrid H2 calibrated | Gemma 4 31B zero-shot |
|---|---|---|---|---|---|---|---|---|
| own (novel) | 19 | 0.154 | 0.214 | 0.200 | 0.180 | 0.260 | 0.202 | 0.263 |
| public | 32 | 0.112 | 0.126 | 0.180 | 0.143 | 0.157 | 0.213 | 0.271 |
