# WofostEnv profile

torch 2.15.0+cu132, NVIDIA GB300, CPU threads 72. Model Wofost81_NWLP_CWB_CNB, float32, envs cycle through 6 NL_8485 crop calendars, random discrete actions (irrigation / N every step).

## Step time vs number of envs

| N | mode | build [s] | first reset [ms] | ms / step | env-steps / s |
|---|---|---|---|---|---|
| 1 | cpu eager | 0.36 | 0.3 | 5.20 | 192 |
| 1 | cuda eager | 1.31 | 1.0 | 20.40 | 49 |
| 1 | cuda graph | 0.29 | 0.7 | 3.55 | 281 |
| 4 | cpu eager | 0.38 | 0.2 | 7.35 | 544 |
| 4 | cuda eager | 0.42 | 0.6 | 20.69 | 193 |
| 4 | cuda graph | 0.29 | 0.5 | 3.47 | 1,154 |
| 16 | cpu eager | 0.39 | 0.2 | 6.52 | 2,455 |
| 16 | cuda eager | 0.33 | 1.0 | 21.56 | 742 |
| 16 | cuda graph | 0.42 | 0.6 | 3.38 | 4,727 |
| 64 | cpu eager | 0.40 | 0.2 | 8.16 | 7,848 |
| 64 | cuda eager | 0.36 | 0.6 | 21.74 | 2,944 |
| 64 | cuda graph | 0.44 | 0.6 | 3.25 | 19,686 |
| 256 | cpu eager | 0.48 | 0.3 | 17.02 | 15,041 |
| 256 | cuda eager | 0.40 | 0.8 | 23.91 | 10,706 |
| 256 | cuda graph | 0.50 | 0.7 | 3.67 | 69,817 |
| 1024 | cpu eager | 0.79 | 0.3 | 23.92 | 42,814 |
| 1024 | cuda eager | 0.87 | 0.6 | 24.21 | 42,299 |
| 1024 | cuda graph | 0.73 | 0.7 | 3.39 | 302,507 |
| 4096 | cuda eager | 2.12 | 0.9 | 24.69 | 165,868 |
| 4096 | cuda graph | 1.99 | 0.7 | 3.96 | 1,034,198 |
| 16384 | cuda eager | 7.76 | 1.0 | 25.57 | 640,741 |
| 16384 | cuda graph | 7.73 | 0.8 | 5.11 | 3,204,172 |
| 65536 | cuda eager | 31.72 | 1.3 | 25.99 | 2,521,689 |
| 65536 | cuda graph | 33.27 | 0.9 | 8.11 | 8,078,191 |

## Seasons with full resets

Back-to-back seasons (until every env terminated), `env.reset()` before each.

| N | mode | episode | reset [ms] | season [s] | steps | ms / step |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 0 | 0.2 | 1.88 | 364 | 5.18 |
| 2 | cpu eager | 1 | 194.8 | 1.90 | 364 | 5.21 |
| 2 | cpu eager | 2 | 204.2 | 1.89 | 364 | 5.19 |
| 2 | cuda eager | 0 | 0.6 | 7.73 | 364 | 21.25 |
| 2 | cuda eager | 1 | 214.4 | 7.68 | 364 | 21.11 |
| 2 | cuda eager | 2 | 218.8 | 7.75 | 364 | 21.30 |
| 2 | cuda graph | 0 | 0.6 | 1.50 | 364 | 4.13 |
| 2 | cuda graph | 1 | 218.7 | 1.49 | 364 | 4.10 |
| 2 | cuda graph | 2 | 222.7 | 1.50 | 364 | 4.12 |
| 256 | cpu eager | 0 | 0.2 | 6.52 | 364 | 17.90 |
| 256 | cpu eager | 1 | 328.1 | 6.53 | 364 | 17.94 |
| 256 | cpu eager | 2 | 332.1 | 6.58 | 364 | 18.08 |
| 256 | cuda eager | 0 | 0.9 | 9.33 | 364 | 25.62 |
| 256 | cuda eager | 1 | 296.7 | 8.00 | 364 | 21.97 |
| 256 | cuda eager | 2 | 289.3 | 8.06 | 364 | 22.15 |
| 256 | cuda graph | 0 | 0.6 | 1.76 | 364 | 4.84 |
| 256 | cuda graph | 1 | 295.3 | 1.78 | 364 | 4.88 |
| 256 | cuda graph | 2 | 302.3 | 1.77 | 364 | 4.88 |

## Rolling partial resets

Finished envs are reset individually (`reset_mask`, random year with complete weather) while the others continue; 2 seasons worth of steps.

| N | mode | ms / step | reset calls | envs reset | ms / reset call | reset share of time |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 5.22 | 3 | 4 | 6.0 | 0% |
| 2 | cuda eager | 21.33 | 3 | 4 | 21.5 | 0% |
| 2 | cuda graph | 4.15 | 3 | 4 | 26.8 | 3% |
| 256 | cpu eager | 18.12 | 3 | 512 | 98.6 | 2% |
| 256 | cuda eager | 25.15 | 3 | 512 | 104.7 | 2% |
| 256 | cuda graph | 5.11 | 3 | 512 | 107.4 | 8% |
