# WofostEnv profile

torch 2.15.0+cu132, NVIDIA GB300, CPU threads 72. Model Wofost81_WLP_CWB, float32, envs cycle through 6 NL_8485 crop calendars, random discrete actions (irrigation / N every step).

## Step time vs number of envs

| N | mode | build [s] | first reset [ms] | ms / step | env-steps / s |
|---|---|---|---|---|---|
| 1 | cpu eager | 0.36 | 0.2 | 4.70 | 213 |
| 1 | cuda eager | 1.28 | 1.1 | 19.13 | 52 |
| 1 | cuda graph | 0.29 | 0.6 | 3.45 | 290 |
| 4 | cpu eager | 0.39 | 0.2 | 5.54 | 722 |
| 4 | cuda eager | 0.33 | 0.6 | 19.97 | 200 |
| 4 | cuda graph | 0.39 | 0.8 | 3.45 | 1,158 |
| 16 | cpu eager | 0.30 | 0.2 | 6.28 | 2,549 |
| 16 | cuda eager | 0.46 | 0.9 | 21.57 | 742 |
| 16 | cuda graph | 0.32 | 0.6 | 3.32 | 4,812 |
| 64 | cpu eager | 0.44 | 0.2 | 5.92 | 10,818 |
| 64 | cuda eager | 0.40 | 0.6 | 20.30 | 3,152 |
| 64 | cuda graph | 0.35 | 0.7 | 3.22 | 19,859 |
| 256 | cpu eager | 0.53 | 0.3 | 21.92 | 11,676 |
| 256 | cuda eager | 0.58 | 0.9 | 28.20 | 9,078 |
| 256 | cuda graph | 0.54 | 0.8 | 3.68 | 69,548 |
| 1024 | cpu eager | 0.83 | 0.5 | 21.94 | 46,674 |
| 1024 | cuda eager | 0.92 | 1.1 | 23.85 | 42,942 |
| 1024 | cuda graph | 0.75 | 0.6 | 3.32 | 308,667 |
| 4096 | cuda eager | 2.05 | 0.7 | 23.27 | 175,992 |
| 4096 | cuda graph | 2.07 | 0.7 | 3.92 | 1,045,891 |
| 16384 | cuda eager | 7.63 | 0.8 | 24.02 | 682,006 |
| 16384 | cuda graph | 7.50 | 0.7 | 5.11 | 3,203,632 |
| 65536 | cuda eager | 31.84 | 1.2 | 24.35 | 2,691,253 |
| 65536 | cuda graph | 34.20 | 0.8 | 7.99 | 8,202,980 |

## Seasons with full resets

Back-to-back seasons (until every env terminated), `env.reset()` before each.

| N | mode | episode | reset [ms] | season [s] | steps | ms / step |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 0 | 0.2 | 1.80 | 364 | 4.96 |
| 2 | cpu eager | 1 | 218.2 | 1.80 | 364 | 4.95 |
| 2 | cpu eager | 2 | 205.2 | 1.94 | 364 | 5.33 |
| 2 | cuda eager | 0 | 0.5 | 7.19 | 364 | 19.75 |
| 2 | cuda eager | 1 | 211.5 | 7.24 | 364 | 19.90 |
| 2 | cuda eager | 2 | 216.8 | 7.31 | 364 | 20.09 |
| 2 | cuda graph | 0 | 0.7 | 1.50 | 364 | 4.13 |
| 2 | cuda graph | 1 | 220.4 | 1.47 | 364 | 4.03 |
| 2 | cuda graph | 2 | 208.9 | 1.46 | 364 | 4.01 |
| 256 | cpu eager | 0 | 0.2 | 6.34 | 364 | 17.42 |
| 256 | cpu eager | 1 | 324.7 | 6.33 | 364 | 17.39 |
| 256 | cpu eager | 2 | 367.8 | 6.54 | 364 | 17.98 |
| 256 | cuda eager | 0 | 1.0 | 8.36 | 364 | 22.98 |
| 256 | cuda eager | 1 | 324.4 | 7.51 | 364 | 20.64 |
| 256 | cuda eager | 2 | 331.6 | 7.53 | 364 | 20.70 |
| 256 | cuda graph | 0 | 0.6 | 1.75 | 364 | 4.81 |
| 256 | cuda graph | 1 | 311.5 | 1.77 | 364 | 4.87 |
| 256 | cuda graph | 2 | 319.5 | 1.77 | 364 | 4.86 |

## Rolling partial resets

Finished envs are reset individually (`reset_mask`, random year with complete weather) while the others continue; 2 seasons worth of steps.

| N | mode | ms / step | reset calls | envs reset | ms / reset call | reset share of time |
|---|---|---|---|---|---|---|
| 2 | cpu eager | 5.08 | 3 | 4 | 5.8 | 0% |
| 2 | cuda eager | 20.04 | 3 | 4 | 20.3 | 0% |
| 2 | cuda graph | 4.14 | 3 | 4 | 26.0 | 3% |
| 256 | cpu eager | 17.51 | 3 | 512 | 91.8 | 2% |
| 256 | cuda eager | 22.26 | 3 | 512 | 95.4 | 2% |
| 256 | cuda graph | 4.93 | 3 | 512 | 98.7 | 8% |
