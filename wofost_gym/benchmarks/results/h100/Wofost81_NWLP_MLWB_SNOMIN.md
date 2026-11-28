# WofostEnv profile

torch 2.15.0+cu132, NVIDIA H100 80GB HBM3, CPU threads 112. Model Wofost81_NWLP_MLWB_SNOMIN, float32, envs cycle through 6 NL_8485 crop calendars, random discrete actions (irrigation / N every step).

## Step time vs number of envs

| N | mode | build [s] | first reset [ms] | ms / step | env-steps / s |
|---|---|---|---|---|---|
| 1 | cpu eager | 0.42 | 0.3 | 8.25 | 121 |
| 1 | cuda eager | 0.87 | 8.5 | 23.24 | 43 |
| 1 | cuda graph | 0.36 | 0.5 | 8.11 | 123 |
| 4 | cpu eager | 0.47 | 0.2 | 8.46 | 473 |
| 4 | cuda eager | 0.45 | 0.4 | 23.00 | 174 |
| 4 | cuda graph | 0.37 | 0.4 | 8.25 | 485 |
| 16 | cpu eager | 0.48 | 0.2 | 8.68 | 1,843 |
| 16 | cuda eager | 0.46 | 0.4 | 23.44 | 683 |
| 16 | cuda graph | 0.40 | 0.4 | 8.27 | 1,935 |
| 64 | cpu eager | 0.53 | 0.3 | 12.75 | 5,019 |
| 64 | cuda eager | 0.49 | 0.4 | 24.91 | 2,569 |
| 64 | cuda graph | 0.54 | 0.4 | 8.48 | 7,544 |
| 256 | cpu eager | 0.63 | 0.3 | 19.91 | 12,861 |
| 256 | cuda eager | 0.62 | 0.5 | 23.94 | 10,695 |
| 256 | cuda graph | 0.62 | 0.4 | 9.40 | 27,236 |
| 1024 | cpu eager | 1.18 | 0.4 | 26.47 | 38,687 |
| 1024 | cuda eager | 1.08 | 0.5 | 24.20 | 42,312 |
| 1024 | cuda graph | 1.04 | 0.4 | 9.49 | 107,916 |
| 4096 | cuda eager | 3.25 | 0.5 | 24.44 | 167,596 |
| 4096 | cuda graph | 3.31 | 0.4 | 10.36 | 395,238 |
| 16384 | cuda eager | 13.59 | 0.6 | 25.82 | 634,550 |
| 16384 | cuda graph | 14.29 | 0.7 | 12.13 | 1,350,835 |
| 65536 | cuda eager | 56.94 | 0.6 | 25.88 | 2,531,891 |
| 65536 | cuda graph | 60.34 | 2.1 | 18.31 | 3,578,443 |

## Seasons with full resets

Back-to-back seasons (until every env terminated), `env.reset()` before each.

| N | mode | episode | reset [ms] | season [s] | steps | ms / step |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 0 | 0.2 | 3.05 | 364 | 8.39 |
| 2 | cpu eager | 1 | 207.0 | 3.03 | 364 | 8.33 |
| 2 | cpu eager | 2 | 226.6 | 3.05 | 364 | 8.38 |
| 2 | cuda eager | 0 | 0.4 | 8.37 | 364 | 22.99 |
| 2 | cuda eager | 1 | 254.9 | 8.39 | 364 | 23.05 |
| 2 | cuda eager | 2 | 219.6 | 8.36 | 364 | 22.96 |
| 2 | cuda graph | 0 | 0.3 | 3.21 | 364 | 8.81 |
| 2 | cuda graph | 1 | 234.5 | 3.22 | 364 | 8.85 |
| 2 | cuda graph | 2 | 243.4 | 3.23 | 364 | 8.86 |
| 256 | cpu eager | 0 | 0.3 | 5.81 | 364 | 15.95 |
| 256 | cpu eager | 1 | 331.3 | 5.73 | 364 | 15.75 |
| 256 | cpu eager | 2 | 330.1 | 5.75 | 364 | 15.81 |
| 256 | cuda eager | 0 | 0.4 | 8.70 | 364 | 23.91 |
| 256 | cuda eager | 1 | 339.4 | 8.75 | 364 | 24.05 |
| 256 | cuda eager | 2 | 334.4 | 8.81 | 364 | 24.19 |
| 256 | cuda graph | 0 | 0.3 | 4.12 | 364 | 11.32 |
| 256 | cuda graph | 1 | 367.5 | 4.13 | 364 | 11.34 |
| 256 | cuda graph | 2 | 341.2 | 4.11 | 364 | 11.28 |

## Rolling partial resets

Finished envs are reset individually (`reset_mask`, random year with complete weather) while the others continue; 2 seasons worth of steps.

| N | mode | ms / step | reset calls | envs reset | ms / reset call | reset share of time |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 8.20 | 3 | 4 | 8.2 | 0% |
| 2 | cuda eager | 23.20 | 3 | 4 | 20.1 | 0% |
| 2 | cuda graph | 8.96 | 3 | 4 | 24.6 | 1% |
| 256 | cpu eager | 15.71 | 3 | 512 | 89.2 | 2% |
| 256 | cuda eager | 24.02 | 3 | 512 | 92.0 | 2% |
| 256 | cuda graph | 11.42 | 3 | 512 | 101.5 | 4% |
