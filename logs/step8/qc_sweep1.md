# QC report: sweep `sweep1` (repeat `sweep2`)

- configurations: 1488 from 51 kernels
- status: {'ok': 1486, 'unstable': 2}
- ncu status: {'ok': 1488}
- static features joined: 1488 / 1488
- label CV (ok configs): median 0.0055, p90 0.0264, p99 0.0452
- label < 2 us: 0; < 10 us: 105; batched labels: 105
- label range: 2.51 us .. 80.3 ms
- ncu time / event label (cold labels): median 0.961, IQR 0.916-0.981, n=1381
- configs with other processes on GPU 0: 0
- SM clock seen by nvidia-smi: [1350] MHz; temperature 52-57 C
- drift (repeat / label): median 1.001, p5 0.994, p95 1.019, n=1488

## Not ok

| kernel | n | block | status | label_cv |
|---|---|---|---|---|
| sgemm_naive | 3072 | 64 | unstable | 0.0506 |
| vec_mul | 262144 | 128 | unstable | 0.05313 |
