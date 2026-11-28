# WofostEnv profile

torch 2.15.0+cu132, NVIDIA H100 80GB HBM3, CPU threads 112. Model Wofost81_WLP_CWB, float32, envs cycle through 6 NL_8485 crop calendars, random discrete actions (irrigation / N every step).

## Step time vs number of envs

| N | mode | build [s] | first reset [ms] | ms / step | env-steps / s |
|---|---|---|---|---|---|
| 1 | cpu eager | 0.41 | 0.3 | 4.95 | 202 |
| 1 | cuda eager | 0.80 | 0.5 | 11.39 | 88 |
| 1 | cuda graph | 0.29 | 0.4 | 4.77 | 210 |
| 4 | cpu eager | 0.45 | 0.2 | 5.10 | 784 |
| 4 | cuda eager | 0.33 | 0.4 | 11.41 | 350 |
| 4 | cuda graph | 0.40 | 0.4 | 4.78 | 836 |
| 16 | cpu eager | 0.35 | 0.2 | 4.85 | 3,296 |
| 16 | cuda eager | 0.40 | 0.4 | 11.56 | 1,384 |
| 16 | cuda graph | 0.32 | 0.3 | 4.84 | 3,303 |
| 64 | cpu eager | 0.44 | 0.2 | 5.54 | 11,558 |
| 64 | cuda eager | 0.40 | 0.3 | 12.11 | 5,284 |
| 64 | cuda graph | 0.33 | 0.3 | 4.92 | 12,998 |
| 256 | cpu eager | 0.53 | 0.3 | 11.05 | 23,159 |
| 256 | cuda eager | 0.46 | 0.4 | 13.24 | 19,331 |
| 256 | cuda graph | 0.49 | 0.4 | 5.41 | 47,296 |
| 1024 | cpu eager | 0.74 | 0.4 | 13.95 | 73,417 |
| 1024 | cuda eager | 0.79 | 0.4 | 12.75 | 80,315 |
| 1024 | cuda graph | 0.73 | 0.4 | 5.35 | 191,351 |
| 4096 | cuda eager | 1.97 | 0.4 | 13.64 | 300,245 |
| 4096 | cuda graph | 2.02 | 0.5 | 6.11 | 670,515 |
| 16384 | cuda eager | 7.66 | 0.5 | 14.00 | 1,170,338 |
| 16384 | cuda graph | 7.81 | 0.4 | 7.67 | 2,136,692 |
| 65536 | cuda eager | 32.73 | 0.8 | 15.15 | 4,326,804 |
| 65536 | cuda graph | 36.12 | 2.6 | 12.98 | 5,049,264 |

## Seasons with full resets

Back-to-back seasons (until every env terminated), `env.reset()` before each.

| N | mode | episode | reset [ms] | season [s] | steps | ms / step |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 0 | 0.2 | 1.65 | 364 | 4.53 |
| 2 | cpu eager | 1 | 208.4 | 1.65 | 364 | 4.54 |
| 2 | cpu eager | 2 | 217.1 | 1.58 | 364 | 4.34 |
| 2 | cuda eager | 0 | 0.3 | 4.35 | 364 | 11.96 |
| 2 | cuda eager | 1 | 208.4 | 4.36 | 364 | 11.98 |
| 2 | cuda eager | 2 | 210.0 | 4.31 | 364 | 11.84 |
| 2 | cuda graph | 0 | 0.3 | 1.93 | 364 | 5.30 |
| 2 | cuda graph | 1 | 222.9 | 1.93 | 364 | 5.31 |
| 2 | cuda graph | 2 | 212.6 | 1.92 | 364 | 5.28 |
| 256 | cpu eager | 0 | 0.3 | 4.05 | 364 | 11.12 |
| 256 | cpu eager | 1 | 301.8 | 4.09 | 364 | 11.24 |
| 256 | cpu eager | 2 | 290.5 | 4.09 | 364 | 11.22 |
| 256 | cuda eager | 0 | 0.3 | 4.49 | 364 | 12.35 |
| 256 | cuda eager | 1 | 288.2 | 4.46 | 364 | 12.25 |
| 256 | cuda eager | 2 | 335.0 | 4.46 | 364 | 12.24 |
| 256 | cuda graph | 0 | 0.3 | 2.38 | 364 | 6.54 |
| 256 | cuda graph | 1 | 285.0 | 2.38 | 364 | 6.54 |
| 256 | cuda graph | 2 | 290.8 | 2.38 | 364 | 6.54 |

## Rolling partial resets

Finished envs are reset individually (`reset_mask`, random year with complete weather) while the others continue; 2 seasons worth of steps.

| N | mode | ms / step | reset calls | envs reset | ms / reset call | reset share of time |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 4.36 | 3 | 4 | 5.5 | 1% |
| 2 | cuda eager | 11.80 | 3 | 4 | 11.9 | 0% |
| 2 | cuda graph | 5.30 | 3 | 4 | 15.5 | 1% |
| 256 | cpu eager | 9.24 | 3 | 512 | 87.4 | 4% |
| 256 | cuda eager | 12.52 | 3 | 512 | 90.9 | 3% |
| 256 | cuda graph | 6.61 | 3 | 512 | 98.4 | 6% |
