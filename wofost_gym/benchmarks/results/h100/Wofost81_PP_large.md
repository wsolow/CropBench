# WofostEnv profile

torch 2.15.0+cu132, NVIDIA H100 80GB HBM3, CPU threads 112. Model Wofost81_PP, float32, envs cycle through 6 NL_8485 crop calendars, random discrete actions (irrigation / N every step).

## Step time vs number of envs

| N | mode | build [s] | first reset [ms] | ms / step | env-steps / s |
|---|---|---|---|---|---|
| 131072 | cuda eager | 65.42 | 0.8 | 19.70 | 6,652,234 |
| 131072 | cuda graph | 74.43 | 0.5 | 19.18 | 6,835,036 |
| 262144 | cuda eager | 141.48 | 4.6 | 31.80 | 8,242,823 |
| 262144 | cuda graph | 153.40 | 16.3 | 32.81 | 7,989,407 |

## Seasons with full resets

Back-to-back seasons (until every env terminated), `env.reset()` before each.

| N | mode | episode | reset [ms] | season [s] | steps | ms / step |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 0 | 0.2 | 1.44 | 364 | 3.97 |
| 2 | cpu eager | 1 | 237.6 | 1.38 | 364 | 3.80 |
| 2 | cpu eager | 2 | 217.7 | 1.46 | 364 | 4.02 |
| 2 | cuda eager | 0 | 0.4 | 3.72 | 364 | 10.21 |
| 2 | cuda eager | 1 | 212.5 | 3.72 | 364 | 10.22 |
| 2 | cuda eager | 2 | 219.1 | 3.80 | 364 | 10.43 |
| 2 | cuda graph | 0 | 0.3 | 1.76 | 364 | 4.83 |
| 2 | cuda graph | 1 | 231.1 | 1.76 | 364 | 4.83 |
| 2 | cuda graph | 2 | 200.7 | 1.74 | 364 | 4.79 |
| 256 | cpu eager | 0 | 0.3 | 3.62 | 364 | 9.96 |
| 256 | cpu eager | 1 | 287.5 | 3.36 | 364 | 9.24 |
| 256 | cpu eager | 2 | 321.6 | 3.24 | 364 | 8.90 |
| 256 | cuda eager | 0 | 0.7 | 4.15 | 364 | 11.41 |
| 256 | cuda eager | 1 | 299.0 | 3.91 | 364 | 10.74 |
| 256 | cuda eager | 2 | 352.3 | 3.92 | 364 | 10.77 |
| 256 | cuda graph | 0 | 0.3 | 2.18 | 364 | 5.99 |
| 256 | cuda graph | 1 | 300.2 | 2.18 | 364 | 6.00 |
| 256 | cuda graph | 2 | 287.1 | 2.22 | 364 | 6.10 |

## Rolling partial resets

Finished envs are reset individually (`reset_mask`, random year with complete weather) while the others continue; 2 seasons worth of steps.

| N | mode | ms / step | reset calls | envs reset | ms / reset call | reset share of time |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 3.93 | 3 | 4 | 5.8 | 1% |
| 2 | cuda eager | 10.16 | 3 | 4 | 11.1 | 0% |
| 2 | cuda graph | 4.82 | 3 | 4 | 14.4 | 1% |
| 256 | cpu eager | 9.03 | 3 | 512 | 98.8 | 4% |
| 256 | cuda eager | 10.94 | 3 | 512 | 92.9 | 3% |
| 256 | cuda graph | 6.12 | 3 | 512 | 95.7 | 6% |
