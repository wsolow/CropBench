# WofostEnv profile

torch 2.15.0+cu132, NVIDIA GeForce RTX 4070 Laptop GPU, CPU threads 16. Model Wofost81_NWLP_CWB_CNB, float32, envs cycle through 6 NL_8485 crop calendars, random discrete actions (irrigation / N every step).

## Step time vs number of envs

| N | mode | build [s] | first reset [ms] | ms / step | env-steps / s |
|---|---|---|---|---|---|
| 1 | cpu eager | 0.37 | 0.3 | 6.94 | 144 |
| 1 | cuda eager | 0.66 | 0.7 | 20.15 | 50 |
| 1 | cuda graph | 0.28 | 0.7 | 2.68 | 372 |
| 4 | cpu eager | 0.40 | 0.3 | 7.13 | 561 |
| 4 | cuda eager | 0.31 | 0.6 | 20.09 | 199 |
| 4 | cuda graph | 0.43 | 0.6 | 3.01 | 1,329 |
| 16 | cpu eager | 0.26 | 0.3 | 7.21 | 2,220 |
| 16 | cuda eager | 0.42 | 0.6 | 20.32 | 787 |
| 16 | cuda graph | 0.31 | 0.6 | 3.03 | 5,286 |
| 64 | cpu eager | 0.48 | 0.3 | 7.88 | 8,123 |
| 64 | cuda eager | 0.29 | 0.6 | 20.35 | 3,146 |
| 64 | cuda graph | 0.45 | 0.6 | 3.04 | 21,030 |
| 256 | cpu eager | 0.38 | 0.3 | 10.23 | 25,035 |
| 256 | cuda eager | 0.57 | 0.6 | 20.46 | 12,511 |
| 256 | cuda graph | 0.53 | 0.6 | 3.10 | 82,514 |
| 1024 | cpu eager | 0.93 | 0.4 | 14.46 | 70,792 |
| 1024 | cuda eager | 0.90 | 0.6 | 21.93 | 46,698 |
| 1024 | cuda graph | 1.07 | 0.7 | 3.50 | 292,802 |
| 4096 | cuda eager | 3.19 | 0.6 | 20.98 | 195,237 |
| 4096 | cuda graph | 3.30 | 0.7 | 4.17 | 982,624 |

## Seasons with full resets

Back-to-back seasons (until every env terminated), `env.reset()` before each.

| N | mode | episode | reset [ms] | season [s] | steps | ms / step |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 0 | 0.3 | 2.62 | 364 | 7.21 |
| 2 | cpu eager | 1 | 158.3 | 2.60 | 364 | 7.15 |
| 2 | cpu eager | 2 | 147.8 | 2.61 | 364 | 7.16 |
| 2 | cuda eager | 0 | 0.6 | 7.47 | 364 | 20.52 |
| 2 | cuda eager | 1 | 174.0 | 7.43 | 364 | 20.40 |
| 2 | cuda eager | 2 | 175.9 | 7.47 | 364 | 20.52 |
| 2 | cuda graph | 0 | 0.5 | 1.14 | 364 | 3.14 |
| 2 | cuda graph | 1 | 179.0 | 1.08 | 364 | 2.96 |
| 2 | cuda graph | 2 | 178.7 | 1.09 | 364 | 2.98 |
| 256 | cpu eager | 0 | 0.3 | 4.29 | 364 | 11.80 |
| 256 | cpu eager | 1 | 688.6 | 3.81 | 364 | 10.46 |
| 256 | cpu eager | 2 | 271.1 | 3.84 | 364 | 10.55 |
| 256 | cuda eager | 0 | 0.6 | 7.56 | 364 | 20.76 |
| 256 | cuda eager | 1 | 464.3 | 7.61 | 364 | 20.89 |
| 256 | cuda eager | 2 | 334.8 | 7.59 | 364 | 20.84 |
| 256 | cuda graph | 0 | 0.6 | 1.58 | 364 | 4.35 |
| 256 | cuda graph | 1 | 295.9 | 1.52 | 364 | 4.18 |
| 256 | cuda graph | 2 | 301.6 | 1.53 | 364 | 4.20 |

## Rolling partial resets

Finished envs are reset individually (`reset_mask`, random year with complete weather) while the others continue; 2 seasons worth of steps.

| N | mode | ms / step | reset calls | envs reset | ms / reset call | reset share of time |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 7.28 | 2 | 4 | 8.8 | 0% |
| 2 | cuda eager | 20.38 | 2 | 4 | 20.7 | 0% |
| 2 | cuda graph | 3.19 | 2 | 4 | 27.4 | 2% |
| 256 | cpu eager | 28.28 | 3 | 512 | 141.4 | 2% |
| 256 | cuda eager | 21.02 | 3 | 512 | 132.6 | 3% |
| 256 | cuda graph | 4.33 | 3 | 512 | 134.2 | 11% |
