# WofostEnv profile

torch 2.15.0+cu132, NVIDIA H100 80GB HBM3, CPU threads 112. Model Wofost81_NWLP_CWB_CNB, float32, envs cycle through 6 NL_8485 crop calendars, random discrete actions (irrigation / N every step).

## Step time vs number of envs

| N | mode | build [s] | first reset [ms] | ms / step | env-steps / s |
|---|---|---|---|---|---|
| 1 | cpu eager | 0.54 | 0.3 | 4.25 | 235 |
| 1 | cuda eager | 0.85 | 0.5 | 11.07 | 90 |
| 1 | cuda graph | 0.31 | 0.5 | 4.83 | 207 |
| 4 | cpu eager | 0.56 | 0.2 | 4.52 | 885 |
| 4 | cuda eager | 0.40 | 0.4 | 12.94 | 309 |
| 4 | cuda graph | 0.31 | 0.3 | 4.87 | 822 |
| 16 | cpu eager | 0.74 | 0.2 | 4.72 | 3,387 |
| 16 | cuda eager | 0.32 | 0.4 | 12.73 | 1,257 |
| 16 | cuda graph | 0.44 | 0.4 | 4.91 | 3,261 |
| 64 | cpu eager | 0.43 | 0.2 | 5.21 | 12,276 |
| 64 | cuda eager | 0.32 | 0.4 | 12.94 | 4,946 |
| 64 | cuda graph | 0.51 | 0.4 | 4.95 | 12,917 |
| 256 | cpu eager | 0.50 | 0.3 | 11.32 | 22,615 |
| 256 | cuda eager | 0.46 | 0.4 | 13.37 | 19,142 |
| 256 | cuda graph | 0.51 | 0.5 | 5.48 | 46,739 |
| 1024 | cpu eager | 0.87 | 0.3 | 11.60 | 88,239 |
| 1024 | cuda eager | 0.72 | 0.4 | 15.04 | 68,100 |
| 1024 | cuda graph | 0.76 | 0.5 | 5.41 | 189,201 |
| 4096 | cuda eager | 2.07 | 0.4 | 14.38 | 284,836 |
| 4096 | cuda graph | 2.00 | 0.5 | 6.18 | 662,640 |
| 16384 | cuda eager | 7.49 | 0.5 | 15.92 | 1,029,253 |
| 16384 | cuda graph | 7.99 | 0.6 | 7.69 | 2,130,156 |
| 65536 | cuda eager | 33.38 | 0.8 | 16.27 | 4,027,323 |
| 65536 | cuda graph | 35.89 | 1.0 | 13.05 | 5,020,017 |

## Seasons with full resets

Back-to-back seasons (until every env terminated), `env.reset()` before each.

| N | mode | episode | reset [ms] | season [s] | steps | ms / step |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 0 | 0.2 | 1.62 | 364 | 4.45 |
| 2 | cpu eager | 1 | 206.0 | 1.65 | 364 | 4.54 |
| 2 | cpu eager | 2 | 210.4 | 1.60 | 364 | 4.40 |
| 2 | cuda eager | 0 | 0.4 | 4.73 | 364 | 12.99 |
| 2 | cuda eager | 1 | 202.0 | 4.74 | 364 | 13.02 |
| 2 | cuda eager | 2 | 200.4 | 4.67 | 364 | 12.83 |
| 2 | cuda graph | 0 | 0.3 | 2.01 | 364 | 5.52 |
| 2 | cuda graph | 1 | 206.0 | 1.95 | 364 | 5.34 |
| 2 | cuda graph | 2 | 212.9 | 1.95 | 364 | 5.36 |
| 256 | cpu eager | 0 | 0.3 | 3.40 | 364 | 9.33 |
| 256 | cpu eager | 1 | 279.1 | 3.42 | 364 | 9.40 |
| 256 | cpu eager | 2 | 272.7 | 3.38 | 364 | 9.28 |
| 256 | cuda eager | 0 | 0.3 | 4.88 | 364 | 13.41 |
| 256 | cuda eager | 1 | 279.8 | 4.91 | 364 | 13.49 |
| 256 | cuda eager | 2 | 275.5 | 4.90 | 364 | 13.45 |
| 256 | cuda graph | 0 | 0.3 | 2.45 | 364 | 6.72 |
| 256 | cuda graph | 1 | 301.4 | 2.45 | 364 | 6.74 |
| 256 | cuda graph | 2 | 282.1 | 2.45 | 364 | 6.74 |

## Rolling partial resets

Finished envs are reset individually (`reset_mask`, random year with complete weather) while the others continue; 2 seasons worth of steps.

| N | mode | ms / step | reset calls | envs reset | ms / reset call | reset share of time |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 4.42 | 3 | 4 | 5.3 | 0% |
| 2 | cuda eager | 12.91 | 3 | 4 | 12.7 | 0% |
| 2 | cuda graph | 5.39 | 3 | 4 | 17.1 | 1% |
| 256 | cpu eager | 9.60 | 3 | 512 | 83.4 | 3% |
| 256 | cuda eager | 13.54 | 3 | 512 | 90.2 | 3% |
| 256 | cuda graph | 6.78 | 3 | 512 | 92.9 | 5% |
