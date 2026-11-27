# Benchmark: one WOFOST 8.1 season (NWLP_CWB_CNB, 365 days)

Scalar oracle (pcse_ref, one field at a time): 0.36 s per field-season.

GPU: NVIDIA GeForce RTX 4070 Laptop GPU; torch 2.15.0+cu132.

| device | dtype | mode | N envs | season wall time [s] | ms per simulated day | ms per env-season | speed-up vs scalar |
|---|---|---|---|---|---|---|---|
| cpu | float64 | eager | 6 | 2.7 | 7.39 | 449.4 | 0.8x |
| cpu | float64 | eager | 48 | 2.96 | 8.11 | 61.69 | 5.8x |
| cpu | float64 | eager | 384 | 5.11 | 14.0 | 13.31 | 27.1x |
| cpu | float64 | eager | 3072 | 28.77 | 78.83 | 9.37 | 38.5x |
| cpu | float32 | eager | 6 | 3.06 | 8.39 | 510.28 | 0.7x |
| cpu | float32 | eager | 48 | 3.21 | 8.78 | 66.78 | 5.4x |
| cpu | float32 | eager | 384 | 4.44 | 12.18 | 11.57 | 31.2x |
| cpu | float32 | eager | 3072 | 12.64 | 34.64 | 4.12 | 87.6x |
| cuda | float32 | eager | 6 | 8.1 | 22.2 | 1350.63 | 0.3x |
| cuda | float32 | eager | 48 | 8.15 | 22.33 | 169.79 | 2.1x |
| cuda | float32 | eager | 384 | 8.8 | 24.1 | 22.9 | 15.8x |
| cuda | float32 | eager | 3072 | 10.84 | 29.7 | 3.53 | 102.3x |
| cuda | float32 | eager | 12288 | 20.72 | 56.76 | 1.69 | 214.0x |
| cuda | float64 | eager | 6 | 8.05 | 22.04 | 1341.03 | 0.3x |
| cuda | float64 | eager | 48 | 8.14 | 22.29 | 169.5 | 2.1x |
| cuda | float64 | eager | 384 | 8.45 | 23.15 | 22.01 | 16.4x |
| cuda | float64 | eager | 3072 | 12.11 | 33.19 | 3.94 | 91.5x |
| cuda | float64 | eager | 12288 | 20.9 | 57.27 | 1.7 | 212.1x |
| cuda | float32 | CUDA graph | 6 | 1.47 | 4.02 | 244.85 | 1.5x |
| cuda | float32 | CUDA graph | 48 | 1.5 | 4.1 | 31.2 | 11.6x |
| cuda | float32 | CUDA graph | 384 | 1.91 | 5.24 | 4.98 | 72.5x |
| cuda | float32 | CUDA graph | 3072 | 7.36 | 20.17 | 2.4 | 150.5x |
| cuda | float32 | CUDA graph | 12288 | 23.55 | 64.51 | 1.92 | 188.3x |
| cuda | float64 | CUDA graph | 6 | 1.49 | 4.08 | 247.96 | 1.5x |
| cuda | float64 | CUDA graph | 48 | 1.56 | 4.27 | 32.5 | 11.1x |
| cuda | float64 | CUDA graph | 384 | 2.05 | 5.6 | 5.33 | 67.7x |
| cuda | float64 | CUDA graph | 3072 | 8.02 | 21.98 | 2.61 | 138.2x |
| cuda | float64 | CUDA graph | 12288 | 27.02 | 74.04 | 2.2 | 164.0x |

Run with `python -m harness.benchmark`. Season wall time includes engine setup (weather table, parameters) and, in CUDA graph mode, the two recorded eager steps and the capture.

### Steady state per simulated day (mid-season, `python -m harness.profile_step [--graph]`, CUDA float32, N = 6)

| config | round 2 eager | round 3 eager | round 3 CUDA graph |
|---|---|---|---|
| NWLP_CWB_CNB | 43 ms (3160 launches, GPU busy 5.0 ms) | 21 ms (1607 launches) | **2.1 ms** (1 launch, GPU busy 2.3 ms) |
| NWLP_MLWB_SNOMIN | 50 ms (4187 launches) | (layered model not tuned further) | **4.6 ms** |

Season wall times above include about 0.7 s of setup. CUDA graph mode is best up to a few thousand
fields. At N = 12288 the GPU itself is the limit, and graph mode is slightly slower than eager:
static control runs the masked crop-start reset every day, and the per-step copy-back of the
state buffers includes the (N, M) leaf arrays. Round 2 eager at N = 6 took 15.2 s per season;
round 3 takes 8.1 s (eager) and 1.5 s (CUDA graph).

