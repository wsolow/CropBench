# WofostEnv profile

torch 2.15.0+cu132, NVIDIA H100 80GB HBM3, CPU threads 112. Model Wofost81_NWLP_MLWB_SNOMIN, float32, envs cycle through 6 NL_8485 crop calendars, random discrete actions (irrigation / N every step).

## Step time vs number of envs

| N | mode | build [s] | first reset [ms] | ms / step | env-steps / s |
|---|---|---|---|---|---|
| 131072 | cuda eager | 118.10 | 8.2 | 29.95 | 4,376,978 |
| 131072 | cuda graph | 129.67 | 1.0 | 26.64 | 4,919,986 |
| 262144 | cuda eager | 245.73 | 0.7 | 45.04 | 5,819,880 |
| 262144 | cuda graph | 256.30 | 1.3 | 43.07 | 6,086,472 |

## Seasons with full resets

Back-to-back seasons (until every env terminated), `env.reset()` before each.

| N | mode | episode | reset [ms] | season [s] | steps | ms / step |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 0 | 0.3 | 3.10 | 364 | 8.53 |
| 2 | cpu eager | 1 | 311.2 | 3.07 | 364 | 8.43 |
| 2 | cpu eager | 2 | 314.5 | 3.10 | 364 | 8.52 |
| 2 | cuda eager | 0 | 0.4 | 9.26 | 364 | 25.44 |
| 2 | cuda eager | 1 | 233.0 | 9.40 | 364 | 25.81 |
| 2 | cuda eager | 2 | 263.4 | 9.24 | 364 | 25.38 |
| 2 | cuda graph | 0 | 0.3 | 3.25 | 364 | 8.92 |
| 2 | cuda graph | 1 | 231.1 | 3.23 | 364 | 8.87 |
| 2 | cuda graph | 2 | 236.7 | 3.23 | 364 | 8.88 |
| 256 | cpu eager | 0 | 0.3 | 5.27 | 364 | 14.49 |
| 256 | cpu eager | 1 | 356.7 | 5.47 | 364 | 15.03 |
| 256 | cpu eager | 2 | 335.7 | 5.61 | 364 | 15.41 |
| 256 | cuda eager | 0 | 0.4 | 9.59 | 364 | 26.33 |
| 256 | cuda eager | 1 | 394.3 | 9.56 | 364 | 26.26 |
| 256 | cuda eager | 2 | 366.0 | 9.57 | 364 | 26.28 |
| 256 | cuda graph | 0 | 0.3 | 4.21 | 364 | 11.57 |
| 256 | cuda graph | 1 | 361.8 | 4.14 | 364 | 11.36 |
| 256 | cuda graph | 2 | 354.7 | 4.20 | 364 | 11.53 |

## Rolling partial resets

Finished envs are reset individually (`reset_mask`, random year with complete weather) while the others continue; 2 seasons worth of steps.

| N | mode | ms / step | reset calls | envs reset | ms / reset call | reset share of time |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 8.55 | 3 | 4 | 8.1 | 0% |
| 2 | cuda eager | 25.36 | 3 | 4 | 21.4 | 0% |
| 2 | cuda graph | 9.03 | 3 | 4 | 27.5 | 1% |
| 256 | cpu eager | 15.68 | 3 | 512 | 95.6 | 2% |
| 256 | cuda eager | 26.30 | 3 | 512 | 102.7 | 2% |
| 256 | cuda graph | 11.59 | 3 | 512 | 105.6 | 4% |
