# WofostEnv profile

torch 2.15.0+cu132, NVIDIA GB300, CPU threads 72. Model Wofost81_WLP_MLWB, float32, envs cycle through 6 NL_8485 crop calendars, random discrete actions (irrigation / N every step).

## Step time vs number of envs

| N | mode | build [s] | first reset [ms] | ms / step | env-steps / s |
|---|---|---|---|---|---|
| 1 | cpu eager | 0.37 | 0.3 | 6.08 | 164 |
| 1 | cuda eager | 1.44 | 761.8 | 24.55 | 41 |
| 1 | cuda graph | 0.32 | 0.6 | 4.06 | 247 |
| 4 | cpu eager | 0.42 | 0.2 | 6.36 | 629 |
| 4 | cuda eager | 0.46 | 0.7 | 25.30 | 158 |
| 4 | cuda graph | 0.36 | 0.6 | 3.99 | 1,003 |
| 16 | cpu eager | 0.46 | 0.2 | 6.68 | 2,395 |
| 16 | cuda eager | 0.40 | 0.7 | 26.24 | 610 |
| 16 | cuda graph | 0.50 | 0.8 | 3.88 | 4,128 |
| 64 | cpu eager | 0.50 | 0.3 | 8.80 | 7,273 |
| 64 | cuda eager | 0.57 | 0.8 | 26.45 | 2,420 |
| 64 | cuda graph | 0.42 | 0.7 | 3.79 | 16,889 |
| 256 | cpu eager | 0.67 | 0.3 | 20.41 | 12,540 |
| 256 | cuda eager | 0.69 | 1.0 | 27.70 | 9,243 |
| 256 | cuda graph | 0.63 | 0.7 | 4.22 | 60,605 |
| 1024 | cpu eager | 1.16 | 0.4 | 32.69 | 31,322 |
| 1024 | cuda eager | 1.41 | 0.8 | 28.22 | 36,292 |
| 1024 | cuda graph | 1.10 | 0.7 | 3.93 | 260,232 |
| 4096 | cuda eager | 3.18 | 0.6 | 28.77 | 142,378 |
| 4096 | cuda graph | 3.22 | 0.7 | 4.61 | 888,664 |
| 16384 | cuda eager | 12.94 | 0.7 | 34.94 | 468,917 |
| 16384 | cuda graph | 13.64 | 0.9 | 5.79 | 2,829,814 |
| 65536 | cuda eager | 52.17 | 0.7 | 30.30 | 2,162,588 |
| 65536 | cuda graph | 54.34 | 0.8 | 8.75 | 7,487,266 |

## Seasons with full resets

Back-to-back seasons (until every env terminated), `env.reset()` before each.

| N | mode | episode | reset [ms] | season [s] | steps | ms / step |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 0 | 0.2 | 2.39 | 364 | 6.56 |
| 2 | cpu eager | 1 | 216.2 | 2.49 | 364 | 6.83 |
| 2 | cpu eager | 2 | 198.4 | 2.31 | 364 | 6.35 |
| 2 | cuda eager | 0 | 0.6 | 9.29 | 364 | 25.52 |
| 2 | cuda eager | 1 | 263.5 | 9.34 | 364 | 25.66 |
| 2 | cuda eager | 2 | 263.2 | 9.27 | 364 | 25.47 |
| 2 | cuda graph | 0 | 0.6 | 1.74 | 364 | 4.78 |
| 2 | cuda graph | 1 | 270.6 | 1.69 | 364 | 4.65 |
| 2 | cuda graph | 2 | 274.4 | 1.69 | 364 | 4.65 |
| 256 | cpu eager | 0 | 0.2 | 7.40 | 364 | 20.32 |
| 256 | cpu eager | 1 | 408.4 | 7.63 | 364 | 20.96 |
| 256 | cpu eager | 2 | 426.9 | 7.83 | 364 | 21.51 |
| 256 | cuda eager | 0 | 0.9 | 10.50 | 364 | 28.85 |
| 256 | cuda eager | 1 | 393.8 | 9.69 | 364 | 26.61 |
| 256 | cuda eager | 2 | 390.4 | 9.85 | 364 | 27.07 |
| 256 | cuda graph | 0 | 0.6 | 2.25 | 364 | 6.18 |
| 256 | cuda graph | 1 | 530.2 | 2.24 | 364 | 6.15 |
| 256 | cuda graph | 2 | 379.1 | 2.26 | 364 | 6.20 |

## Rolling partial resets

Finished envs are reset individually (`reset_mask`, random year with complete weather) while the others continue; 2 seasons worth of steps.

| N | mode | ms / step | reset calls | envs reset | ms / reset call | reset share of time |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 6.44 | 3 | 4 | 7.2 | 0% |
| 2 | cuda eager | 25.51 | 3 | 4 | 25.3 | 0% |
| 2 | cuda graph | 4.72 | 3 | 4 | 31.0 | 3% |
| 256 | cpu eager | 21.57 | 3 | 512 | 131.8 | 2% |
| 256 | cuda eager | 28.95 | 3 | 512 | 100.0 | 1% |
| 256 | cuda graph | 6.28 | 3 | 512 | 104.1 | 6% |
