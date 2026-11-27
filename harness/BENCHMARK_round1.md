# Benchmark: one WOFOST 8.1 season (NWLP_CWB_CNB, 365 days)

Scalar oracle (pcse_ref, one field at a time): 0.38 s per field-season.

GPU: NVIDIA GeForce RTX 4070 Laptop GPU; torch 2.15.0+cu132.

| device | dtype | N envs | wall time [s] | ms per env-season | speed-up vs scalar |
|---|---|---|---|---|---|
| cpu | float64 | 6 | 4.21 | 701.19 | 0.5x |
| cpu | float64 | 48 | 4.67 | 97.36 | 3.9x |
| cpu | float64 | 384 | 6.91 | 17.98 | 21.1x |
| cpu | float64 | 3072 | 34.22 | 11.14 | 34.1x |
| cpu | float32 | 6 | 4.93 | 821.34 | 0.5x |
| cpu | float32 | 48 | 4.77 | 99.28 | 3.8x |
| cpu | float32 | 384 | 6.29 | 16.38 | 23.2x |
| cpu | float32 | 3072 | 15.34 | 4.99 | 76.1x |
| cuda | float32 | 6 | 15.33 | 2554.69 | 0.1x |
| cuda | float32 | 48 | 15.37 | 320.27 | 1.2x |
| cuda | float32 | 384 | 16.5 | 42.96 | 8.8x |
| cuda | float32 | 3072 | 20.53 | 6.68 | 56.9x |
| cuda | float32 | 12288 | 36.07 | 2.94 | 129.5x |
| cuda | float64 | 6 | 15.46 | 2576.21 | 0.1x |
| cuda | float64 | 48 | 15.34 | 319.56 | 1.2x |
| cuda | float64 | 384 | 15.94 | 41.5 | 9.2x |
| cuda | float64 | 3072 | 21.85 | 7.11 | 53.4x |
| cuda | float64 | 12288 | 37.83 | 3.08 | 123.5x |

Run with `python -m harness.benchmark`. The batched step is launch-bound (thousands of small kernels plus a few host syncs per day), so wall time is nearly flat in N until the device saturates.
