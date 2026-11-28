# WofostEnv profile

torch 2.15.0+cu132, NVIDIA H100 80GB HBM3, CPU threads 112. Model Wofost81_PP, float32, envs cycle through 6 NL_8485 crop calendars, random discrete actions (irrigation / N every step).

## Step time vs number of envs

| N | mode | build [s] | first reset [ms] | ms / step | env-steps / s |
|---|---|---|---|---|---|
| 1 | cpu eager | 4.67 | 0.3 | 3.72 | 269 |
| 1 | cuda eager | 0.90 | 0.5 | 9.87 | 101 |
| 1 | cuda graph | 0.31 | 0.4 | 4.28 | 234 |
| 4 | cpu eager | 0.53 | 0.3 | 6.16 | 650 |
| 4 | cuda eager | 0.65 | 0.5 | 13.84 | 289 |
| 4 | cuda graph | 0.71 | 0.5 | 4.43 | 903 |
| 16 | cpu eager | 0.85 | 0.3 | 4.14 | 3,865 |
| 16 | cuda eager | 0.43 | 0.4 | 9.64 | 1,661 |
| 16 | cuda graph | 0.32 | 0.4 | 4.35 | 3,675 |
| 64 | cpu eager | 0.74 | 0.2 | 4.56 | 14,034 |
| 64 | cuda eager | 0.34 | 0.4 | 11.74 | 5,454 |
| 64 | cuda graph | 0.56 | 0.4 | 4.46 | 14,352 |
| 256 | cpu eager | 0.57 | 0.2 | 8.42 | 30,391 |
| 256 | cuda eager | 0.44 | 1.0 | 12.33 | 20,764 |
| 256 | cuda graph | 0.50 | 0.4 | 4.92 | 52,061 |
| 1024 | cpu eager | 0.76 | 0.3 | 12.96 | 79,026 |
| 1024 | cuda eager | 0.83 | 0.4 | 12.62 | 81,120 |
| 1024 | cuda graph | 0.80 | 0.5 | 4.88 | 209,848 |
| 4096 | cuda eager | 2.07 | 0.4 | 12.93 | 316,800 |
| 4096 | cuda graph | 2.09 | 0.5 | 5.61 | 729,761 |
| 16384 | cuda eager | 7.55 | 0.6 | 13.31 | 1,231,390 |
| 16384 | cuda graph | 7.82 | 0.6 | 7.10 | 2,306,211 |
| 65536 | cuda eager | 33.16 | 0.7 | 13.97 | 4,692,216 |
| 65536 | cuda graph | 34.60 | 0.6 | 12.40 | 5,286,989 |

## Seasons with full resets

Back-to-back seasons (until every env terminated), `env.reset()` before each.

| N | mode | episode | reset [ms] | season [s] | steps | ms / step |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 0 | 0.2 | 1.42 | 364 | 3.90 |
| 2 | cpu eager | 1 | 200.5 | 1.50 | 364 | 4.13 |
| 2 | cpu eager | 2 | 199.8 | 1.42 | 364 | 3.91 |
| 2 | cuda eager | 0 | 0.4 | 4.13 | 364 | 11.34 |
| 2 | cuda eager | 1 | 194.3 | 4.11 | 364 | 11.30 |
| 2 | cuda eager | 2 | 199.9 | 4.20 | 364 | 11.54 |
| 2 | cuda graph | 0 | 0.3 | 1.75 | 364 | 4.82 |
| 2 | cuda graph | 1 | 243.4 | 1.76 | 364 | 4.84 |
| 2 | cuda graph | 2 | 201.9 | 1.76 | 364 | 4.83 |
| 256 | cpu eager | 0 | 0.2 | 2.86 | 364 | 7.85 |
| 256 | cpu eager | 1 | 280.5 | 2.79 | 364 | 7.67 |
| 256 | cpu eager | 2 | 268.7 | 2.83 | 364 | 7.79 |
| 256 | cuda eager | 0 | 0.4 | 4.25 | 364 | 11.66 |
| 256 | cuda eager | 1 | 297.3 | 4.21 | 364 | 11.56 |
| 256 | cuda eager | 2 | 274.2 | 4.20 | 364 | 11.55 |
| 256 | cuda graph | 0 | 0.4 | 2.24 | 364 | 6.17 |
| 256 | cuda graph | 1 | 340.8 | 2.23 | 364 | 6.14 |
| 256 | cuda graph | 2 | 280.1 | 2.23 | 364 | 6.13 |

## Rolling partial resets

Finished envs are reset individually (`reset_mask`, random year with complete weather) while the others continue; 2 seasons worth of steps.

| N | mode | ms / step | reset calls | envs reset | ms / reset call | reset share of time |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 4.01 | 3 | 4 | 5.0 | 1% |
| 2 | cuda eager | 11.39 | 3 | 4 | 12.1 | 0% |
| 2 | cuda graph | 4.87 | 3 | 4 | 15.2 | 1% |
| 256 | cpu eager | 7.50 | 3 | 512 | 91.0 | 5% |
| 256 | cuda eager | 11.62 | 3 | 512 | 91.2 | 3% |
| 256 | cuda graph | 6.27 | 3 | 512 | 103.5 | 6% |
