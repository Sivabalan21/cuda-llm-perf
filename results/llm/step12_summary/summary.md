| method | coverage | median abs log10 | gm ratio | within 2x | bias log10 | Spearman (kernel median) | regret mean | top-1 hit | <10 us median abs log10 | 1-sample median abs log10 | 80% interval coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|
| direct_zero / gemini-3.1-flash-lite-think | 1.00 | 0.270 | 2.590 | 0.533 | -0.022 | 0.979 | 0.182 | 0.247 | 0.167 | 0.328 | 0.221 |
| direct_cot / gemini-3.5-flash-lite-think | 0.52 | 0.247 | 2.048 | 0.596 | -0.183 | 0.979 | 0.093 | 0.186 | 0.139 | 0.264 | 0.242 |
| direct_zero / gemini-3.5-flash-lite-think | 1.00 | 0.257 | 2.259 | 0.559 | -0.071 | 0.973 | 0.182 | 0.193 | 0.179 | 0.372 | 0.241 |
| B0 (baseline, group_kfold) | 1.00 | 0.502 | 3.676 | 0.243 | -0.007 | 0.982 | 0.130 | 0.307 | 0.540 | — | — |
| B1 (baseline, group_kfold) | 1.00 | 0.319 | 3.186 | 0.482 | -0.319 | 0.977 | 0.285 | 0.306 | 0.141 | — | — |
| B2 (baseline, group_kfold) | 1.00 | 0.135 | 1.642 | 0.764 | 0.007 | 0.978 | 0.243 | 0.354 | 0.209 | — | — |
| B3 (baseline, group_kfold) | 1.00 | 0.551 | 4.586 | 0.315 | 0.033 | 0.960 | 0.123 | 0.291 | 0.614 | — | — |
| B4 (baseline, group_kfold) | 1.00 | 0.160 | 1.804 | 0.752 | 0.027 | 0.985 | 0.051 | 0.337 | 0.191 | — | — |
