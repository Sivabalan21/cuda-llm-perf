| A | B | kernels | median A | median B | median diff (A-B) | A better on | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| 3.1 Pro few-shot | B2 calibrated roofline (ncu) | 51 | 0.162 | 0.105 | +0.018 | 22/51 | 0.0765 | 1 |
| 3.1 Pro few-shot | B4 XGBoost + ncu | 51 | 0.162 | 0.147 | -0.003 | 26/51 | 0.757 | 1 |
| 3.1 Pro hybrid H2 calibrated | B2 calibrated roofline (ncu) | 51 | 0.161 | 0.105 | +0.002 | 23/51 | 0.437 | 1 |
| 3.1 Pro hybrid H2 calibrated | B4 XGBoost + ncu | 51 | 0.161 | 0.147 | -0.020 | 29/51 | 0.426 | 1 |
| 3.1 Pro hybrid H2 calibrated | 3.1 Pro few-shot | 51 | 0.161 | 0.162 | -0.016 | 29/51 | 0.186 | 1 |
| 3.5 Flash-Lite hybrid H2 calibrated | 3.5 Flash-Lite few-shot | 51 | 0.189 | 0.184 | +0.005 | 25/51 | 0.881 | 1 |
| 3.1 Flash-Lite hybrid H2 calibrated | 3.1 Flash-Lite zero-shot | 51 | 0.200 | 0.218 | -0.028 | 32/51 | 0.0191 | 0.401 |
| 3.1 Pro hybrid H3 XGBoost | B4 XGBoost + ncu | 51 | 0.218 | 0.147 | +0.021 | 24/51 | 0.0341 | 0.683 |
| 3.1 Pro hybrid H3 XGBoost | B3 XGBoost static | 51 | 0.218 | 0.589 | -0.288 | 42/51 | 1.45e-06 | 4.06e-05 |
| 3.5 Flash-Lite hybrid H3 XGBoost | B3 XGBoost static | 51 | 0.211 | 0.589 | -0.292 | 39/51 | 1.43e-05 | 0.000371 |
| 3.1 Pro zero-shot | 3.1 Pro CoT | 51 | 0.222 | 0.205 | -0.009 | 28/51 | 0.524 | 1 |
| 3.1 Pro zero-shot | 3.1 Pro few-shot | 51 | 0.222 | 0.162 | +0.003 | 25/51 | 0.465 | 1 |
| 3.5 Flash-Lite zero-shot | 3.5 Flash-Lite CoT | 51 | 0.218 | 0.178 | -0.003 | 27/51 | 0.459 | 1 |
| 3.5 Flash-Lite zero-shot | 3.5 Flash-Lite few-shot | 51 | 0.218 | 0.184 | +0.019 | 24/51 | 0.183 | 1 |
| 3.1 Flash-Lite zero-shot | 3.1 Flash-Lite CoT | 51 | 0.218 | 0.271 | +0.000 | 25/51 | 0.823 | 1 |
| 3.1 Flash-Lite zero-shot | 3.1 Flash-Lite few-shot | 51 | 0.218 | 0.287 | -0.004 | 27/51 | 0.873 | 1 |
| 3.1 Pro zero-shot | 3.5 Flash-Lite zero-shot | 51 | 0.222 | 0.218 | -0.016 | 31/51 | 0.0559 | 1 |
| 3.1 Pro few-shot | 3.5 Flash-Lite few-shot | 51 | 0.162 | 0.184 | -0.001 | 26/51 | 0.97 | 1 |
| Gemma 4 31B zero-shot | 3.1 Pro zero-shot | 51 | 0.259 | 0.222 | +0.033 | 15/51 | 0.00522 | 0.12 |
| Gemma 4 31B few-shot | 3.1 Pro few-shot | 51 | 0.206 | 0.162 | +0.024 | 21/51 | 0.171 | 1 |
| 3.5 Flash-Lite zero-shot [no GPU specs] | 3.5 Flash-Lite zero-shot | 51 | 0.271 | 0.218 | -0.012 | 27/51 | 0.91 | 1 |
| 3.5 Flash-Lite zero-shot [no grid] | 3.5 Flash-Lite zero-shot | 51 | 0.186 | 0.218 | -0.018 | 29/51 | 0.177 | 1 |
| 3.1 Pro zero-shot [no GPU specs] | 3.1 Pro zero-shot | 51 | 0.280 | 0.222 | +0.060 | 13/51 | 0.0177 | 0.39 |
| 3.1 Pro zero-shot [no grid] | 3.1 Pro zero-shot | 51 | 0.180 | 0.222 | -0.007 | 27/51 | 0.653 | 1 |
| Qwen 1.5B LoRA | Qwen 1.5B frozen + head | 51 | 0.460 | 0.593 | -0.118 | 35/51 | 0.000286 | 0.00687 |
| Qwen 1.5B LoRA | B3 XGBoost static | 51 | 0.460 | 0.589 | -0.138 | 30/51 | 0.0559 | 1 |
| Qwen 1.5B LoRA | B4 XGBoost + ncu | 51 | 0.460 | 0.147 | +0.274 | 6/51 | 1.59e-06 | 4.3e-05 |
| Qwen 1.5B LoRA | 3.1 Pro few-shot | 51 | 0.460 | 0.162 | +0.286 | 13/51 | 2.46e-05 | 0.000616 |
