# WofostEnv profile

torch 2.15.0+cu132, NVIDIA GB300, CPU threads 72. Model Wofost81_NWLP_MLWB_SNOMIN, float32, envs cycle through 6 NL_8485 crop calendars, random discrete actions (irrigation / N every step).

## Step time vs number of envs

| N | mode | build [s] | first reset [ms] | ms / step | env-steps / s |
|---|---|---|---|---|---|
| 1 | cpu eager | 0.39 | 0.3 | 11.73 | 85 |
| 1 | cuda eager | 1.38 | 20.4 | 40.65 | 25 |
| 1 | cuda graph | 0.34 | 0.7 | 5.76 | 173 |
| 4 | cpu eager | 0.42 | 0.3 | 9.56 | 419 |
| 4 | cuda eager | 0.45 | 0.7 | 41.52 | 96 |
| 4 | cuda graph | 0.39 | 0.8 | 5.67 | 706 |
| 16 | cpu eager | 0.47 | 0.2 | 10.02 | 1,597 |
| 16 | cuda eager | 0.48 | 0.7 | 41.91 | 382 |
| 16 | cuda graph | 0.41 | 0.8 | 5.52 | 2,897 |
| 64 | cpu eager | 0.54 | 0.3 | 12.51 | 5,116 |
| 64 | cuda eager | 0.53 | 0.7 | 43.37 | 1,476 |
| 64 | cuda graph | 0.52 | 0.7 | 5.36 | 11,940 |
| 256 | cpu eager | 0.61 | 0.3 | 27.04 | 9,466 |
| 256 | cuda eager | 0.74 | 0.8 | 45.46 | 5,632 |
| 256 | cuda graph | 0.65 | 0.7 | 5.94 | 43,118 |
| 1024 | cpu eager | 1.25 | 0.3 | 35.29 | 29,021 |
| 1024 | cuda eager | 1.23 | 0.8 | 45.85 | 22,334 |
| 1024 | cuda graph | 1.10 | 0.7 | 5.63 | 182,034 |
| 4096 | cuda eager | 3.74 | 1.0 | 46.75 | 87,612 |
| 4096 | cuda graph | 3.30 | 0.8 | 6.50 | 629,870 |
| 16384 | cuda eager | 13.29 | 0.8 | 46.41 | 353,042 |
| 16384 | cuda graph | 13.35 | 0.7 | 7.81 | 2,097,437 |
| 65536 | cuda eager | 53.55 | 0.8 | 47.05 | 1,393,003 |
| 65536 | cuda graph | 55.92 | 0.9 | 11.17 | 5,865,495 |

## Seasons with full resets

Back-to-back seasons (until every env terminated), `env.reset()` before each.

| N | mode | episode | reset [ms] | season [s] | steps | ms / step |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 0 | 0.2 | 3.83 | 364 | 10.52 |
| 2 | cpu eager | 1 | 213.8 | 3.60 | 364 | 9.89 |
| 2 | cpu eager | 2 | 198.0 | 3.56 | 364 | 9.78 |
| 2 | cuda eager | 0 | 0.6 | 15.21 | 364 | 41.78 |
| 2 | cuda eager | 1 | 260.6 | 15.44 | 364 | 42.41 |
| 2 | cuda eager | 2 | 258.8 | 15.48 | 364 | 42.52 |
| 2 | cuda graph | 0 | 0.6 | 2.37 | 364 | 6.50 |
| 2 | cuda graph | 1 | 263.1 | 2.38 | 364 | 6.55 |
| 2 | cuda graph | 2 | 265.4 | 2.34 | 364 | 6.44 |
| 256 | cpu eager | 0 | 0.3 | 10.37 | 364 | 28.50 |
| 256 | cpu eager | 1 | 407.4 | 10.30 | 364 | 28.29 |
| 256 | cpu eager | 2 | 436.9 | 10.36 | 364 | 28.46 |
| 256 | cuda eager | 0 | 0.9 | 17.83 | 364 | 48.99 |
| 256 | cuda eager | 1 | 374.3 | 16.65 | 364 | 45.73 |
| 256 | cuda eager | 2 | 381.9 | 15.92 | 364 | 43.73 |
| 256 | cuda graph | 0 | 0.6 | 2.94 | 364 | 8.08 |
| 256 | cuda graph | 1 | 404.5 | 2.93 | 364 | 8.06 |
| 256 | cuda graph | 2 | 382.9 | 2.94 | 364 | 8.08 |

## Rolling partial resets

Finished envs are reset individually (`reset_mask`, random year with complete weather) while the others continue; 2 seasons worth of steps.

| N | mode | ms / step | reset calls | envs reset | ms / reset call | reset share of time |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 9.82 | 3 | 4 | 9.7 | 0% |
| 2 | cuda eager | 42.16 | 3 | 4 | 35.5 | 0% |
| 2 | cuda graph | 6.59 | 3 | 4 | 42.6 | 3% |
| 256 | cpu eager | 28.20 | 3 | 512 | 106.2 | 2% |
| 256 | cuda eager | 45.11 | 3 | 512 | 112.4 | 1% |
| 256 | cuda graph | 8.37 | 3 | 512 | 116.8 | 5% |
