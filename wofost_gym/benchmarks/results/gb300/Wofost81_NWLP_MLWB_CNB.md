# WofostEnv profile

torch 2.15.0+cu132, NVIDIA GB300, CPU threads 72. Model Wofost81_NWLP_MLWB_CNB, float32, envs cycle through 6 NL_8485 crop calendars, random discrete actions (irrigation / N every step).

## Step time vs number of envs

| N | mode | build [s] | first reset [ms] | ms / step | env-steps / s |
|---|---|---|---|---|---|
| 1 | cpu eager | 0.38 | 0.3 | 6.03 | 166 |
| 1 | cuda eager | 1.40 | 20.5 | 24.02 | 42 |
| 1 | cuda graph | 0.33 | 0.7 | 4.05 | 247 |
| 4 | cpu eager | 0.42 | 0.3 | 6.29 | 636 |
| 4 | cuda eager | 0.43 | 0.6 | 24.87 | 161 |
| 4 | cuda graph | 0.36 | 0.6 | 4.00 | 1,001 |
| 16 | cpu eager | 0.47 | 0.3 | 6.56 | 2,439 |
| 16 | cuda eager | 0.48 | 0.6 | 24.98 | 640 |
| 16 | cuda graph | 0.39 | 0.6 | 3.89 | 4,116 |
| 64 | cpu eager | 0.52 | 0.3 | 12.64 | 5,063 |
| 64 | cuda eager | 0.58 | 0.8 | 33.87 | 1,890 |
| 64 | cuda graph | 0.59 | 0.9 | 3.97 | 16,135 |
| 256 | cpu eager | 0.65 | 0.3 | 19.83 | 12,907 |
| 256 | cuda eager | 0.68 | 0.9 | 28.68 | 8,925 |
| 256 | cuda graph | 0.63 | 0.7 | 4.19 | 61,099 |
| 1024 | cpu eager | 1.21 | 0.3 | 28.32 | 36,152 |
| 1024 | cuda eager | 1.29 | 0.9 | 34.20 | 29,941 |
| 1024 | cuda graph | 1.11 | 0.6 | 3.98 | 257,090 |
| 4096 | cuda eager | 3.42 | 1.0 | 29.59 | 138,404 |
| 4096 | cuda graph | 3.32 | 0.7 | 4.65 | 880,468 |
| 16384 | cuda eager | 12.68 | 0.8 | 29.20 | 561,117 |
| 16384 | cuda graph | 13.11 | 0.7 | 5.84 | 2,806,261 |
| 65536 | cuda eager | 51.48 | 0.9 | 29.74 | 2,203,662 |
| 65536 | cuda graph | 54.86 | 0.8 | 8.83 | 7,424,544 |

## Seasons with full resets

Back-to-back seasons (until every env terminated), `env.reset()` before each.

| N | mode | episode | reset [ms] | season [s] | steps | ms / step |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 0 | 0.3 | 2.81 | 364 | 7.73 |
| 2 | cpu eager | 1 | 209.9 | 2.71 | 364 | 7.46 |
| 2 | cpu eager | 2 | 219.1 | 2.32 | 364 | 6.38 |
| 2 | cuda eager | 0 | 0.6 | 9.13 | 364 | 25.08 |
| 2 | cuda eager | 1 | 267.5 | 9.13 | 364 | 25.08 |
| 2 | cuda eager | 2 | 266.8 | 9.18 | 364 | 25.21 |
| 2 | cuda graph | 0 | 0.5 | 1.72 | 364 | 4.74 |
| 2 | cuda graph | 1 | 272.3 | 1.69 | 364 | 4.64 |
| 2 | cuda graph | 2 | 258.9 | 1.70 | 364 | 4.68 |
| 256 | cpu eager | 0 | 0.3 | 8.11 | 364 | 22.28 |
| 256 | cpu eager | 1 | 412.7 | 7.68 | 364 | 21.10 |
| 256 | cpu eager | 2 | 384.9 | 7.63 | 364 | 20.97 |
| 256 | cuda eager | 0 | 0.8 | 10.40 | 364 | 28.56 |
| 256 | cuda eager | 1 | 411.4 | 9.50 | 364 | 26.10 |
| 256 | cuda eager | 2 | 391.0 | 9.53 | 364 | 26.19 |
| 256 | cuda graph | 0 | 0.6 | 2.26 | 364 | 6.20 |
| 256 | cuda graph | 1 | 504.3 | 2.28 | 364 | 6.27 |
| 256 | cuda graph | 2 | 394.1 | 2.26 | 364 | 6.21 |

## Rolling partial resets

Finished envs are reset individually (`reset_mask`, random year with complete weather) while the others continue; 2 seasons worth of steps.

| N | mode | ms / step | reset calls | envs reset | ms / reset call | reset share of time |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 6.22 | 3 | 4 | 7.1 | 0% |
| 2 | cuda eager | 25.88 | 3 | 4 | 24.9 | 0% |
| 2 | cuda graph | 4.83 | 3 | 4 | 43.3 | 4% |
| 256 | cpu eager | 20.70 | 3 | 512 | 110.1 | 2% |
| 256 | cuda eager | 27.83 | 3 | 512 | 98.5 | 1% |
| 256 | cuda graph | 7.11 | 3 | 512 | 243.8 | 12% |
