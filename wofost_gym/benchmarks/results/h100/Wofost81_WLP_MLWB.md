# WofostEnv profile

torch 2.15.0+cu132, NVIDIA H100 80GB HBM3, CPU threads 112. Model Wofost81_WLP_MLWB, float32, envs cycle through 6 NL_8485 crop calendars, random discrete actions (irrigation / N every step).

## Step time vs number of envs

| N | mode | build [s] | first reset [ms] | ms / step | env-steps / s |
|---|---|---|---|---|---|
| 1 | cpu eager | 0.51 | 0.3 | 5.62 | 178 |
| 1 | cuda eager | 0.95 | 8.9 | 14.45 | 69 |
| 1 | cuda graph | 0.32 | 0.4 | 5.64 | 177 |
| 4 | cpu eager | 0.46 | 0.2 | 6.04 | 663 |
| 4 | cuda eager | 0.44 | 0.4 | 14.46 | 277 |
| 4 | cuda graph | 0.35 | 0.3 | 5.70 | 702 |
| 16 | cpu eager | 0.48 | 0.3 | 6.20 | 2,579 |
| 16 | cuda eager | 0.38 | 0.5 | 15.10 | 1,059 |
| 16 | cuda graph | 0.52 | 0.5 | 5.73 | 2,794 |
| 64 | cpu eager | 0.48 | 0.3 | 9.62 | 6,656 |
| 64 | cuda eager | 0.52 | 0.4 | 15.19 | 4,213 |
| 64 | cuda graph | 0.41 | 0.4 | 5.87 | 10,900 |
| 256 | cpu eager | 0.76 | 0.3 | 13.99 | 18,302 |
| 256 | cuda eager | 0.59 | 0.5 | 15.81 | 16,197 |
| 256 | cuda graph | 0.62 | 0.4 | 6.52 | 39,287 |
| 1024 | cpu eager | 1.11 | 0.3 | 14.82 | 69,106 |
| 1024 | cuda eager | 1.19 | 0.5 | 15.93 | 64,289 |
| 1024 | cuda graph | 1.05 | 0.4 | 6.53 | 156,851 |
| 4096 | cuda eager | 3.08 | 0.4 | 16.55 | 247,510 |
| 4096 | cuda graph | 3.28 | 0.4 | 7.32 | 559,291 |
| 16384 | cuda eager | 13.34 | 0.5 | 17.28 | 948,216 |
| 16384 | cuda graph | 13.82 | 0.5 | 8.93 | 1,835,020 |
| 65536 | cuda eager | 56.37 | 0.7 | 17.58 | 3,727,591 |
| 65536 | cuda graph | 60.49 | 1.3 | 14.58 | 4,495,478 |

## Seasons with full resets

Back-to-back seasons (until every env terminated), `env.reset()` before each.

| N | mode | episode | reset [ms] | season [s] | steps | ms / step |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 0 | 0.2 | 2.01 | 364 | 5.51 |
| 2 | cpu eager | 1 | 201.0 | 2.06 | 364 | 5.66 |
| 2 | cpu eager | 2 | 201.1 | 2.02 | 364 | 5.54 |
| 2 | cuda eager | 0 | 0.4 | 5.49 | 364 | 15.07 |
| 2 | cuda eager | 1 | 239.2 | 5.47 | 364 | 15.03 |
| 2 | cuda eager | 2 | 262.9 | 5.44 | 364 | 14.93 |
| 2 | cuda graph | 0 | 0.4 | 2.29 | 364 | 6.30 |
| 2 | cuda graph | 1 | 229.2 | 2.26 | 364 | 6.20 |
| 2 | cuda graph | 2 | 230.9 | 2.26 | 364 | 6.21 |
| 256 | cpu eager | 0 | 0.3 | 4.00 | 364 | 10.98 |
| 256 | cpu eager | 1 | 348.4 | 5.53 | 364 | 15.19 |
| 256 | cpu eager | 2 | 369.5 | 5.15 | 364 | 14.16 |
| 256 | cuda eager | 0 | 0.4 | 5.75 | 364 | 15.80 |
| 256 | cuda eager | 1 | 390.9 | 5.70 | 364 | 15.65 |
| 256 | cuda eager | 2 | 368.6 | 5.78 | 364 | 15.87 |
| 256 | cuda graph | 0 | 0.3 | 3.04 | 364 | 8.34 |
| 256 | cuda graph | 1 | 432.6 | 3.03 | 364 | 8.33 |
| 256 | cuda graph | 2 | 343.9 | 3.06 | 364 | 8.40 |

## Rolling partial resets

Finished envs are reset individually (`reset_mask`, random year with complete weather) while the others continue; 2 seasons worth of steps.

| N | mode | ms / step | reset calls | envs reset | ms / reset call | reset share of time |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 5.72 | 3 | 4 | 6.3 | 0% |
| 2 | cuda eager | 14.85 | 3 | 4 | 15.6 | 0% |
| 2 | cuda graph | 6.25 | 3 | 4 | 18.3 | 1% |
| 256 | cpu eager | 10.85 | 3 | 512 | 107.2 | 4% |
| 256 | cuda eager | 15.48 | 3 | 512 | 87.6 | 2% |
| 256 | cuda graph | 8.59 | 3 | 512 | 105.7 | 5% |
