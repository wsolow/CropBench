# WofostEnv profile

torch 2.15.0+cu132, NVIDIA GB300, CPU threads 72. Model Wofost81_NWLP_MLWB_SNOMIN, float32, envs cycle through 6 NL_8485 crop calendars, random discrete actions (irrigation / N every step).

## Step time vs number of envs

| N | mode | build [s] | first reset [ms] | ms / step | env-steps / s |
|---|---|---|---|---|---|
| 131072 | cuda eager | 105.38 | 20.9 | 44.44 | 2,949,279 |
| 131072 | cuda graph | 113.77 | 0.7 | 15.09 | 8,688,844 |
| 262144 | cuda eager | 225.87 | 1.0 | 46.15 | 5,680,180 |
| 262144 | cuda graph | 232.59 | 1.0 | 23.30 | 11,250,797 |

## Seasons with full resets

Back-to-back seasons (until every env terminated), `env.reset()` before each.

| N | mode | episode | reset [ms] | season [s] | steps | ms / step |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 0 | 0.2 | 3.40 | 364 | 9.35 |
| 2 | cpu eager | 1 | 198.8 | 3.55 | 364 | 9.75 |
| 2 | cpu eager | 2 | 229.6 | 3.65 | 364 | 10.02 |
| 2 | cuda eager | 0 | 0.7 | 14.96 | 364 | 41.09 |
| 2 | cuda eager | 1 | 262.2 | 14.86 | 364 | 40.82 |
| 2 | cuda eager | 2 | 253.4 | 14.72 | 364 | 40.44 |
| 2 | cuda graph | 0 | 0.7 | 2.35 | 364 | 6.45 |
| 2 | cuda graph | 1 | 262.8 | 2.34 | 364 | 6.43 |
| 2 | cuda graph | 2 | 258.4 | 2.34 | 364 | 6.43 |
| 256 | cpu eager | 0 | 0.3 | 9.42 | 364 | 25.87 |
| 256 | cpu eager | 1 | 363.1 | 9.69 | 364 | 26.61 |
| 256 | cpu eager | 2 | 371.3 | 9.58 | 364 | 26.32 |
| 256 | cuda eager | 0 | 0.8 | 14.93 | 364 | 41.01 |
| 256 | cuda eager | 1 | 401.4 | 15.31 | 364 | 42.06 |
| 256 | cuda eager | 2 | 373.4 | 17.18 | 364 | 47.20 |
| 256 | cuda graph | 0 | 0.6 | 2.90 | 364 | 7.97 |
| 256 | cuda graph | 1 | 382.0 | 2.91 | 364 | 8.00 |
| 256 | cuda graph | 2 | 379.2 | 2.93 | 364 | 8.04 |

## Rolling partial resets

Finished envs are reset individually (`reset_mask`, random year with complete weather) while the others continue; 2 seasons worth of steps.

| N | mode | ms / step | reset calls | envs reset | ms / reset call | reset share of time |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 9.34 | 3 | 4 | 9.1 | 0% |
| 2 | cuda eager | 39.82 | 3 | 4 | 34.9 | 0% |
| 2 | cuda graph | 6.52 | 3 | 4 | 40.0 | 2% |
| 256 | cpu eager | 26.53 | 3 | 512 | 111.5 | 2% |
| 256 | cuda eager | 43.33 | 3 | 512 | 113.2 | 1% |
| 256 | cuda graph | 8.18 | 3 | 512 | 118.2 | 6% |
