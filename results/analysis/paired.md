| A | B | kernels | median A | median B | median diff (A-B) | A better on | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| 3.1 Pro few-shot | B2 calibrated roofline (ncu) | 51 | 0.162 | 0.105 | +0.018 | 22/51 | 0.0765 | 0.994 |
| 3.1 Pro few-shot | B4 XGBoost + ncu | 51 | 0.162 | 0.147 | -0.003 | 26/51 | 0.757 | 1 |
| 3.1 Pro hybrid H2 calibrated | B2 calibrated roofline (ncu) | 51 | 0.161 | 0.105 | +0.002 | 23/51 | 0.437 | 1 |
| 3.1 Pro hybrid H2 calibrated | B4 XGBoost + ncu | 51 | 0.161 | 0.147 | -0.020 | 29/51 | 0.426 | 1 |
| 3.1 Pro hybrid H2 calibrated | 3.1 Pro few-shot | 51 | 0.161 | 0.162 | -0.016 | 29/51 | 0.186 | 1 |
| 3.5 Flash-Lite hybrid H2 calibrated | 3.5 Flash-Lite few-shot | 51 | 0.189 | 0.184 | +0.005 | 25/51 | 0.881 | 1 |
| 3.1 Flash-Lite hybrid H2 calibrated | 3.1 Flash-Lite zero-shot | 51 | 0.200 | 0.218 | -0.028 | 32/51 | 0.0191 | 0.315 |
| 3.1 Pro hybrid H3 XGBoost | B4 XGBoost + ncu | 51 | 0.203 | 0.147 | +0.017 | 23/51 | 0.0304 | 0.456 |
| 3.1 Pro hybrid H3 XGBoost | B3 XGBoost static | 51 | 0.203 | 0.589 | -0.289 | 43/51 | 2.53e-06 | 4.81e-05 |
| 3.5 Flash-Lite hybrid H3 XGBoost | B3 XGBoost static | 51 | 0.212 | 0.589 | -0.289 | 40/51 | 9.68e-06 | 0.000174 |
| 3.1 Pro zero-shot | 3.1 Pro CoT | 51 | 0.222 | 0.205 | -0.009 | 28/51 | 0.524 | 1 |
| 3.1 Pro zero-shot | 3.1 Pro few-shot | 51 | 0.222 | 0.162 | +0.003 | 25/51 | 0.465 | 1 |
| 3.5 Flash-Lite zero-shot | 3.5 Flash-Lite CoT | 51 | 0.218 | 0.178 | -0.003 | 27/51 | 0.459 | 1 |
| 3.5 Flash-Lite zero-shot | 3.5 Flash-Lite few-shot | 51 | 0.218 | 0.184 | +0.019 | 24/51 | 0.183 | 1 |
| 3.1 Flash-Lite zero-shot | 3.1 Flash-Lite CoT | 51 | 0.218 | 0.271 | +0.000 | 25/51 | 0.823 | 1 |
| 3.1 Flash-Lite zero-shot | 3.1 Flash-Lite few-shot | 51 | 0.218 | 0.287 | -0.004 | 27/51 | 0.873 | 1 |
| 3.1 Pro zero-shot | 3.5 Flash-Lite zero-shot | 51 | 0.222 | 0.218 | -0.016 | 31/51 | 0.0559 | 0.782 |
| 3.1 Pro few-shot | 3.5 Flash-Lite few-shot | 51 | 0.162 | 0.184 | -0.001 | 26/51 | 0.97 | 1 |
| Gemma 4 31B zero-shot | 3.1 Pro zero-shot | 11 | 0.276 | 0.269 | +0.091 | 2/11 | 0.0186 | 0.315 |
