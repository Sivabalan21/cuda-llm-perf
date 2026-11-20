# QC report: sweep `smoke`

- configurations: 8 from 7 kernels
- status: {'ok': 8}
- ncu status: {nan: 4, 'ok': 4}
- static features joined: 6 / 8
- label CV (ok configs): median 0.0103, p90 0.0131, p99 0.0137
- label < 2 us: 0; < 10 us: 0; batched labels: 0
- label range: 34.72 us .. 19.0 ms
- ncu time / event label (cold labels): median 0.941, IQR 0.888-0.988, n=4
- configs with other processes on GPU 0: 0
- SM clock seen by nvidia-smi: [1350] MHz; temperature 54-54 C
