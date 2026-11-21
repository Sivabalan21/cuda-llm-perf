| method | coverage | median abs log10 | gm ratio | within 2x | bias log10 | Spearman (kernel median) | regret mean | top-1 hit | <10 us median abs log10 | 1-sample median abs log10 | 80% interval coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|
| direct_cot / gemini-3.1-flash-lite-think | 1.00 | 0.275 | 2.399 | 0.536 | -0.112 | 0.982 | 0.140 | 0.263 | 0.126 | 0.301 | 0.186 |
| direct_fewshot / gemini-3.1-flash-lite-think | 1.00 | 0.277 | 2.448 | 0.538 | 0.130 | 0.983 | 0.230 | 0.233 | 0.248 | 0.298 | 0.141 |
| direct_zero / gemini-3.1-flash-lite-think | 1.00 | 0.270 | 2.590 | 0.533 | -0.022 | 0.979 | 0.182 | 0.247 | 0.167 | 0.328 | 0.221 |
| direct_cot / gemini-3.1-pro-think | 1.00 | 0.228 | 1.932 | 0.605 | -0.207 | 0.988 | 0.100 | 0.360 | 0.232 | 0.273 | 0.303 |
| direct_fewshot / gemini-3.1-pro-think | 1.00 | 0.182 | 1.795 | 0.680 | -0.149 | 0.990 | 0.051 | 0.379 | 0.153 | 0.203 | 0.438 |
| direct_zero / gemini-3.1-pro-think | 1.00 | 0.234 | 1.895 | 0.608 | -0.179 | 0.987 | 0.070 | 0.337 | 0.235 | 0.232 | 0.341 |
| direct_cot / gemini-3.5-flash-lite-think | 1.00 | 0.221 | 2.126 | 0.602 | -0.125 | 0.975 | 0.135 | 0.198 | 0.164 | 0.270 | 0.289 |
| direct_fewshot / gemini-3.5-flash-lite-think | 1.00 | 0.186 | 1.872 | 0.690 | 0.011 | 0.981 | 0.233 | 0.256 | 0.175 | 0.238 | 0.309 |
| direct_zero / gemini-3.5-flash-lite-think | 1.00 | 0.257 | 2.259 | 0.559 | -0.071 | 0.973 | 0.182 | 0.193 | 0.179 | 0.372 | 0.241 |
| B0 (baseline, group_kfold) | 1.00 | 0.502 | 3.676 | 0.243 | -0.007 | 0.982 | 0.130 | 0.307 | 0.540 | — | — |
| B1 (baseline, group_kfold) | 1.00 | 0.319 | 3.186 | 0.482 | -0.319 | 0.977 | 0.285 | 0.306 | 0.141 | — | — |
| B2 (baseline, group_kfold) | 1.00 | 0.135 | 1.642 | 0.764 | 0.007 | 0.978 | 0.243 | 0.354 | 0.209 | — | — |
| B3 (baseline, group_kfold) | 1.00 | 0.551 | 4.586 | 0.315 | 0.033 | 0.960 | 0.123 | 0.291 | 0.614 | — | — |
| B4 (baseline, group_kfold) | 1.00 | 0.160 | 1.804 | 0.752 | 0.027 | 0.985 | 0.051 | 0.337 | 0.191 | — | — |
