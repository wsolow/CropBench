# WofostEnv profile

torch 2.15.0+cu132, NVIDIA GB300, CPU threads 72. Model Wofost81_PP, float32, envs cycle through 6 NL_8485 crop calendars, random discrete actions (irrigation / N every step).

## Step time vs number of envs

| N | mode | build [s] | first reset [ms] | ms / step | env-steps / s |
|---|---|---|---|---|---|
| 131072 | cuda eager | 61.07 | 1.8 | 23.92 | 5,479,870 |
| 131072 | cuda graph | 69.90 | 0.9 | 11.06 | 11,852,475 |
| 262144 | cuda eager | 138.58 | 1.0 | 24.46 | 10,717,786 |
| 262144 | cuda graph | 149.20 | 0.8 | 18.21 | 14,398,887 |

## Seasons with full resets

Back-to-back seasons (until every env terminated), `env.reset()` before each.

| N | mode | episode | reset [ms] | season [s] | steps | ms / step |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 0 | 0.2 | 2.02 | 364 | 5.56 |
| 2 | cpu eager | 1 | 224.8 | 1.82 | 364 | 5.01 |
| 2 | cpu eager | 2 | 256.3 | 1.67 | 364 | 4.58 |
| 2 | cuda eager | 0 | 0.6 | 6.61 | 364 | 18.16 |
| 2 | cuda eager | 1 | 227.0 | 6.81 | 364 | 18.72 |
| 2 | cuda eager | 2 | 228.0 | 6.77 | 364 | 18.61 |
| 2 | cuda graph | 0 | 0.7 | 1.35 | 364 | 3.70 |
| 2 | cuda graph | 1 | 219.8 | 1.35 | 364 | 3.72 |
| 2 | cuda graph | 2 | 220.1 | 1.38 | 364 | 3.79 |
| 256 | cpu eager | 0 | 0.3 | 5.45 | 364 | 14.97 |
| 256 | cpu eager | 1 | 277.5 | 5.48 | 364 | 15.04 |
| 256 | cpu eager | 2 | 283.2 | 5.68 | 364 | 15.61 |
| 256 | cuda eager | 0 | 1.0 | 8.00 | 364 | 21.96 |
| 256 | cuda eager | 1 | 308.8 | 7.27 | 364 | 19.99 |
| 256 | cuda eager | 2 | 292.8 | 7.00 | 364 | 19.24 |
| 256 | cuda graph | 0 | 0.7 | 1.63 | 364 | 4.48 |
| 256 | cuda graph | 1 | 294.1 | 1.64 | 364 | 4.51 |
| 256 | cuda graph | 2 | 296.8 | 1.65 | 364 | 4.54 |

## Rolling partial resets

Finished envs are reset individually (`reset_mask`, random year with complete weather) while the others continue; 2 seasons worth of steps.

| N | mode | ms / step | reset calls | envs reset | ms / reset call | reset share of time |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 4.54 | 3 | 4 | 5.5 | 0% |
| 2 | cuda eager | 18.42 | 3 | 4 | 19.4 | 0% |
| 2 | cuda graph | 3.80 | 3 | 4 | 24.5 | 3% |
| 256 | cpu eager | 15.54 | 3 | 512 | 98.2 | 3% |
| 256 | cuda eager | 20.00 | 3 | 512 | 93.7 | 2% |
| 256 | cuda graph | 4.57 | 3 | 512 | 96.7 | 8% |
