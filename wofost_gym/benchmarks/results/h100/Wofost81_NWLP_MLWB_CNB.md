# WofostEnv profile

torch 2.15.0+cu132, NVIDIA H100 80GB HBM3, CPU threads 112. Model Wofost81_NWLP_MLWB_CNB, float32, envs cycle through 6 NL_8485 crop calendars, random discrete actions (irrigation / N every step).

## Step time vs number of envs

| N | mode | build [s] | first reset [ms] | ms / step | env-steps / s |
|---|---|---|---|---|---|
| 1 | cpu eager | 0.62 | 0.5 | 6.29 | 159 |
| 1 | cuda eager | 0.79 | 8.7 | 14.80 | 68 |
| 1 | cuda graph | 0.34 | 0.5 | 5.71 | 175 |
| 4 | cpu eager | 0.57 | 0.2 | 5.56 | 719 |
| 4 | cuda eager | 0.42 | 0.4 | 15.77 | 254 |
| 4 | cuda graph | 0.39 | 0.4 | 5.72 | 700 |
| 16 | cpu eager | 0.56 | 0.2 | 5.81 | 2,755 |
| 16 | cuda eager | 0.47 | 0.4 | 15.97 | 1,002 |
| 16 | cuda graph | 0.39 | 0.5 | 5.77 | 2,772 |
| 64 | cpu eager | 0.53 | 0.3 | 8.20 | 7,803 |
| 64 | cuda eager | 0.49 | 0.4 | 15.02 | 4,262 |
| 64 | cuda graph | 0.50 | 0.5 | 5.94 | 10,770 |
| 256 | cpu eager | 0.60 | 0.2 | 10.34 | 24,759 |
| 256 | cuda eager | 0.58 | 0.5 | 16.40 | 15,608 |
| 256 | cuda graph | 0.58 | 0.4 | 6.58 | 38,913 |
| 1024 | cpu eager | 1.17 | 0.3 | 13.29 | 77,075 |
| 1024 | cuda eager | 1.16 | 0.4 | 16.40 | 62,455 |
| 1024 | cuda graph | 1.12 | 0.6 | 6.58 | 155,668 |
| 4096 | cuda eager | 3.23 | 0.4 | 18.16 | 225,594 |
| 4096 | cuda graph | 3.31 | 0.4 | 7.35 | 557,532 |
| 16384 | cuda eager | 13.11 | 0.5 | 18.97 | 863,872 |
| 16384 | cuda graph | 13.80 | 0.6 | 8.94 | 1,831,732 |
| 65536 | cuda eager | 55.57 | 0.6 | 17.90 | 3,661,622 |
| 65536 | cuda graph | 61.43 | 1.8 | 14.60 | 4,488,956 |

## Seasons with full resets

Back-to-back seasons (until every env terminated), `env.reset()` before each.

| N | mode | episode | reset [ms] | season [s] | steps | ms / step |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 0 | 0.2 | 2.10 | 364 | 5.76 |
| 2 | cpu eager | 1 | 199.7 | 2.09 | 364 | 5.73 |
| 2 | cpu eager | 2 | 206.9 | 2.05 | 364 | 5.63 |
| 2 | cuda eager | 0 | 0.4 | 5.61 | 364 | 15.42 |
| 2 | cuda eager | 1 | 236.5 | 5.62 | 364 | 15.43 |
| 2 | cuda eager | 2 | 226.3 | 5.57 | 364 | 15.30 |
| 2 | cuda graph | 0 | 0.3 | 2.30 | 364 | 6.33 |
| 2 | cuda graph | 1 | 230.4 | 2.28 | 364 | 6.26 |
| 2 | cuda graph | 2 | 230.4 | 2.27 | 364 | 6.24 |
| 256 | cpu eager | 0 | 0.3 | 3.98 | 364 | 10.95 |
| 256 | cpu eager | 1 | 332.6 | 3.85 | 364 | 10.56 |
| 256 | cpu eager | 2 | 365.8 | 3.85 | 364 | 10.57 |
| 256 | cuda eager | 0 | 0.3 | 5.88 | 364 | 16.16 |
| 256 | cuda eager | 1 | 332.9 | 5.85 | 364 | 16.07 |
| 256 | cuda eager | 2 | 342.5 | 5.85 | 364 | 16.08 |
| 256 | cuda graph | 0 | 0.4 | 3.10 | 364 | 8.51 |
| 256 | cuda graph | 1 | 458.1 | 3.06 | 364 | 8.39 |
| 256 | cuda graph | 2 | 354.0 | 3.07 | 364 | 8.45 |

## Rolling partial resets

Finished envs are reset individually (`reset_mask`, random year with complete weather) while the others continue; 2 seasons worth of steps.

| N | mode | ms / step | reset calls | envs reset | ms / reset call | reset share of time |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 5.72 | 3 | 4 | 7.0 | 0% |
| 2 | cuda eager | 15.47 | 3 | 4 | 15.2 | 0% |
| 2 | cuda graph | 6.34 | 3 | 4 | 18.5 | 1% |
| 256 | cpu eager | 10.88 | 3 | 512 | 85.5 | 3% |
| 256 | cuda eager | 15.80 | 3 | 512 | 88.6 | 2% |
| 256 | cuda graph | 8.69 | 3 | 512 | 125.6 | 6% |
