# Benchmark: one WOFOST 8.1 season (NWLP_CWB_CNB, 365 days)

Scalar oracle (pcse_ref, one field at a time): 0.37 s per field-season.

GPU: NVIDIA GeForce RTX 4070 Laptop GPU; torch 2.15.0+cu132.

| device | dtype | N envs | wall time [s] | ms per env-season | speed-up vs scalar |
|---|---|---|---|---|---|
| cpu | float64 | 6 | 4.52 | 753.99 | 0.5x |
| cpu | float64 | 48 | 5.07 | 105.63 | 3.5x |
| cpu | float64 | 384 | 27.42 | 71.4 | 5.2x |
| cpu | float64 | 3072 | 22.31 | 7.26 | 51.0x |
| cpu | float32 | 6 | 4.86 | 809.7 | 0.5x |
| cpu | float32 | 48 | 5.1 | 106.34 | 3.5x |
| cpu | float32 | 384 | 6.66 | 17.35 | 21.4x |
| cpu | float32 | 3072 | 22.63 | 7.37 | 50.3x |
| cuda | float32 | 6 | 15.22 | 2536.85 | 0.1x |
| cuda | float32 | 48 | 15.25 | 317.8 | 1.2x |
| cuda | float32 | 384 | 15.76 | 41.05 | 9.0x |
| cuda | float32 | 3072 | 18.94 | 6.17 | 60.1x |
| cuda | float32 | 12288 | 29.13 | 2.37 | 156.3x |
| cuda | float64 | 6 | 15.18 | 2530.31 | 0.1x |
| cuda | float64 | 48 | 15.17 | 316.05 | 1.2x |
| cuda | float64 | 384 | 15.57 | 40.54 | 9.1x |
| cuda | float64 | 3072 | 20.19 | 6.57 | 56.4x |
| cuda | float64 | 12288 | 28.85 | 2.35 | 157.8x |

Run with `python -m harness.benchmark` (round 2: sync-free loop, per-field clocks, preloaded weather table, vectorised layered-soil pairs).
The daily loop has no device→host syncs. It is launch-bound: thousands of small kernels per day, about 41 ms per day on this GPU, so wall time is nearly flat in N until the device saturates.
The CPU float64 N=384 row is an outlier from run-to-run noise (CPU thread scheduling): the round-1 run took 6.9 s and float32 at the same N took 6.7 s.

## Round 1 vs round 2 (CUDA)

| dtype | N | round 1 [s] | round 2 [s] | change |
|---|---|---|---|---|
| float32 | 3072 | 20.53 | 18.94 | -8% |
| float32 | 12288 | 36.07 | 29.13 | -19% |
| float64 | 3072 | 21.85 | 20.19 | -8% |
| float64 | 12288 | 37.83 | 28.85 | -24% |

Small N (6-384) is unchanged (~15 s/season): kernel-launch overhead dominates. The next lever would be CUDA graphs or `torch.compile` to fuse kernels. That is possible now that the loop is sync-free, but it was not attempted here. Round-1 table: `BENCHMARK_round1.md`.

