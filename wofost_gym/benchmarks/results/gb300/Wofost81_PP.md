# WofostEnv profile

torch 2.15.0+cu132, NVIDIA GB300, CPU threads 72. Model Wofost81_PP, float32, envs cycle through 6 NL_8485 crop calendars, random discrete actions (irrigation / N every step).

## Step time vs number of envs

| N | mode | build [s] | first reset [ms] | ms / step | env-steps / s |
|---|---|---|---|---|---|
| 1 | cpu eager | 2.47 | 0.2 | 4.23 | 236 |
| 1 | cuda eager | 27.12 | 1.1 | 17.36 | 58 |
| 1 | cuda graph | 0.29 | 0.6 | 3.18 | 315 |
| 4 | cpu eager | 0.40 | 0.3 | 4.52 | 886 |
| 4 | cuda eager | 1.14 | 0.6 | 17.16 | 233 |
| 4 | cuda graph | 0.39 | 0.6 | 3.11 | 1,286 |
| 16 | cpu eager | 0.28 | 0.2 | 4.62 | 3,464 |
| 16 | cuda eager | 0.41 | 0.7 | 17.50 | 914 |
| 16 | cuda graph | 0.30 | 0.6 | 3.01 | 5,311 |
| 64 | cpu eager | 0.41 | 0.2 | 5.32 | 12,036 |
| 64 | cuda eager | 0.42 | 0.8 | 18.37 | 3,485 |
| 64 | cuda graph | 0.33 | 0.7 | 2.96 | 21,631 |
| 256 | cpu eager | 0.53 | 0.3 | 15.16 | 16,891 |
| 256 | cuda eager | 0.59 | 0.8 | 25.43 | 10,067 |
| 256 | cuda graph | 0.54 | 1.4 | 3.41 | 75,078 |
| 1024 | cpu eager | 0.79 | 0.3 | 24.92 | 41,086 |
| 1024 | cuda eager | 0.83 | 0.9 | 26.22 | 39,050 |
| 1024 | cuda graph | 0.78 | 0.6 | 3.07 | 333,551 |
| 4096 | cuda eager | 1.99 | 0.8 | 21.61 | 189,560 |
| 4096 | cuda graph | 2.17 | 0.9 | 3.59 | 1,139,548 |
| 16384 | cuda eager | 7.40 | 0.8 | 21.21 | 772,530 |
| 16384 | cuda graph | 7.55 | 0.7 | 5.01 | 3,272,582 |
| 65536 | cuda eager | 30.93 | 1.1 | 21.62 | 3,030,930 |
| 65536 | cuda graph | 32.12 | 0.8 | 7.59 | 8,630,644 |

## Seasons with full resets

Back-to-back seasons (until every env terminated), `env.reset()` before each.

| N | mode | episode | reset [ms] | season [s] | steps | ms / step |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 0 | 0.2 | 1.59 | 364 | 4.38 |
| 2 | cpu eager | 1 | 197.5 | 1.60 | 364 | 4.39 |
| 2 | cpu eager | 2 | 201.3 | 1.60 | 364 | 4.39 |
| 2 | cuda eager | 0 | 0.6 | 6.35 | 364 | 17.45 |
| 2 | cuda eager | 1 | 205.6 | 6.71 | 364 | 18.44 |
| 2 | cuda eager | 2 | 212.1 | 6.47 | 364 | 17.79 |
| 2 | cuda graph | 0 | 0.6 | 1.32 | 364 | 3.63 |
| 2 | cuda graph | 1 | 214.8 | 1.36 | 364 | 3.75 |
| 2 | cuda graph | 2 | 230.2 | 1.34 | 364 | 3.68 |
| 256 | cpu eager | 0 | 0.2 | 5.32 | 364 | 14.61 |
| 256 | cpu eager | 1 | 316.1 | 5.33 | 364 | 14.65 |
| 256 | cpu eager | 2 | 285.4 | 5.47 | 364 | 15.03 |
| 256 | cuda eager | 0 | 0.7 | 7.08 | 364 | 19.44 |
| 256 | cuda eager | 1 | 285.0 | 6.90 | 364 | 18.94 |
| 256 | cuda eager | 2 | 279.2 | 6.69 | 364 | 18.37 |
| 256 | cuda graph | 0 | 0.6 | 1.63 | 364 | 4.48 |
| 256 | cuda graph | 1 | 286.5 | 1.71 | 364 | 4.71 |
| 256 | cuda graph | 2 | 285.1 | 1.63 | 364 | 4.49 |

## Rolling partial resets

Finished envs are reset individually (`reset_mask`, random year with complete weather) while the others continue; 2 seasons worth of steps.

| N | mode | ms / step | reset calls | envs reset | ms / reset call | reset share of time |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 4.38 | 3 | 4 | 5.2 | 0% |
| 2 | cuda eager | 17.93 | 3 | 4 | 18.9 | 0% |
| 2 | cuda graph | 3.81 | 3 | 4 | 23.9 | 3% |
| 256 | cpu eager | 14.63 | 3 | 512 | 97.1 | 3% |
| 256 | cuda eager | 19.95 | 3 | 512 | 93.0 | 2% |
| 256 | cuda graph | 4.70 | 3 | 512 | 103.0 | 8% |
