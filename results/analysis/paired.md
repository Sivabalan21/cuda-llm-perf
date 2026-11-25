| A | B | kernels | median A | median B | median diff (A-B) [95% CI] | A better on | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| 3.1 Pro few-shot | B2 calibrated roofline (ncu) | 51 | 0.162 | 0.105 | +0.018 [-0.008, +0.107] | 22/51 | 0.0765 | 1 |
| 3.1 Pro few-shot | B4 XGBoost + ncu | 51 | 0.162 | 0.147 | -0.003 [-0.069, +0.102] | 26/51 | 0.757 | 1 |
| 3.1 Pro hybrid H2 calibrated | B2 calibrated roofline (ncu) | 51 | 0.161 | 0.105 | +0.002 [-0.016, +0.018] | 23/51 | 0.437 | 1 |
| 3.1 Pro hybrid H2 calibrated | B4 XGBoost + ncu | 51 | 0.161 | 0.147 | -0.020 [-0.077, +0.046] | 29/51 | 0.426 | 1 |
| 3.1 Pro hybrid H2 calibrated | 3.1 Pro few-shot | 51 | 0.161 | 0.162 | -0.016 [-0.069, +0.016] | 29/51 | 0.186 | 1 |
| 3.5 Flash-Lite hybrid H2 calibrated | 3.5 Flash-Lite few-shot | 51 | 0.189 | 0.184 | +0.005 [-0.063, +0.072] | 25/51 | 0.881 | 1 |
| 3.1 Flash-Lite hybrid H2 calibrated | 3.1 Flash-Lite zero-shot | 51 | 0.200 | 0.218 | -0.028 [-0.118, +0.006] | 32/51 | 0.0191 | 0.401 |
| 3.1 Pro hybrid H3 XGBoost | B4 XGBoost + ncu | 51 | 0.218 | 0.147 | +0.021 [-0.013, +0.086] | 24/51 | 0.0341 | 0.683 |
| 3.1 Pro hybrid H3 XGBoost | B3 XGBoost static | 51 | 0.218 | 0.589 | -0.288 [-0.400, -0.194] | 42/51 | 1.45e-06 | 4.06e-05 |
| 3.5 Flash-Lite hybrid H3 XGBoost | B3 XGBoost static | 51 | 0.211 | 0.589 | -0.292 [-0.441, -0.140] | 39/51 | 1.43e-05 | 0.000371 |
| 3.1 Pro zero-shot | 3.1 Pro CoT | 51 | 0.222 | 0.205 | -0.009 [-0.024, +0.014] | 28/51 | 0.524 | 1 |
| 3.1 Pro zero-shot | 3.1 Pro few-shot | 51 | 0.222 | 0.162 | +0.003 [-0.009, +0.026] | 25/51 | 0.465 | 1 |
| 3.5 Flash-Lite zero-shot | 3.5 Flash-Lite CoT | 51 | 0.218 | 0.178 | -0.003 [-0.031, +0.049] | 27/51 | 0.459 | 1 |
| 3.5 Flash-Lite zero-shot | 3.5 Flash-Lite few-shot | 51 | 0.218 | 0.184 | +0.019 [-0.029, +0.118] | 24/51 | 0.183 | 1 |
| 3.1 Flash-Lite zero-shot | 3.1 Flash-Lite CoT | 51 | 0.218 | 0.271 | +0.000 [-0.018, +0.026] | 25/51 | 0.823 | 1 |
| 3.1 Flash-Lite zero-shot | 3.1 Flash-Lite few-shot | 51 | 0.218 | 0.287 | -0.004 [-0.085, +0.062] | 27/51 | 0.873 | 1 |
| 3.1 Pro zero-shot | 3.5 Flash-Lite zero-shot | 51 | 0.222 | 0.218 | -0.016 [-0.095, +0.015] | 31/51 | 0.0559 | 1 |
| 3.1 Pro few-shot | 3.5 Flash-Lite few-shot | 51 | 0.162 | 0.184 | -0.001 [-0.034, +0.022] | 26/51 | 0.97 | 1 |
| Gemma 4 31B zero-shot | 3.1 Pro zero-shot | 51 | 0.259 | 0.222 | +0.033 [+0.007, +0.073] | 15/51 | 0.00522 | 0.12 |
| Gemma 4 31B few-shot | 3.1 Pro few-shot | 51 | 0.206 | 0.162 | +0.024 [-0.008, +0.054] | 21/51 | 0.171 | 1 |
| 3.5 Flash-Lite zero-shot [no GPU specs] | 3.5 Flash-Lite zero-shot | 51 | 0.271 | 0.218 | -0.012 [-0.056, +0.093] | 27/51 | 0.91 | 1 |
| 3.5 Flash-Lite zero-shot [no grid] | 3.5 Flash-Lite zero-shot | 51 | 0.186 | 0.218 | -0.018 [-0.054, +0.010] | 29/51 | 0.177 | 1 |
| 3.1 Pro zero-shot [no GPU specs] | 3.1 Pro zero-shot | 51 | 0.280 | 0.222 | +0.060 [+0.037, +0.108] | 13/51 | 0.0177 | 0.39 |
| 3.1 Pro zero-shot [no grid] | 3.1 Pro zero-shot | 51 | 0.180 | 0.222 | -0.007 [-0.015, +0.013] | 27/51 | 0.653 | 1 |
| Qwen 1.5B LoRA | Qwen 1.5B frozen + head | 51 | 0.460 | 0.593 | -0.118 [-0.175, -0.059] | 35/51 | 0.000286 | 0.00687 |
| Qwen 1.5B LoRA | B3 XGBoost static | 51 | 0.460 | 0.589 | -0.138 [-0.241, +0.047] | 30/51 | 0.0559 | 1 |
| Qwen 1.5B LoRA | B4 XGBoost + ncu | 51 | 0.460 | 0.147 | +0.274 [+0.160, +0.407] | 6/51 | 1.59e-06 | 4.3e-05 |
| Qwen 1.5B LoRA | 3.1 Pro few-shot | 51 | 0.460 | 0.162 | +0.286 [+0.119, +0.516] | 13/51 | 2.46e-05 | 0.000616 |
