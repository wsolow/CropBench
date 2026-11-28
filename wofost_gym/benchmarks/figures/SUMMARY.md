# Profiling summary

Peak throughput in simulated field-days per second, CUDA-graph mode, float32, best batch size per device. Speedup is relative to scalar PCSE 6.1.0 on one CPU core, taken as 152 field-days/s (2.4 s per 365-day season, laptop measurement; re-time on the H100 node).

| Configuration | GB300 peak | at N | speedup | H100 peak | at N | speedup | GB300 / H100 |
|---|---|---|---|---|---|---|---|
| PP | 14.40M | 262,144 | 94,656x | 7.99M | 262,144 | 52,535x | 1.80 |
| WLP_CWB | 8.20M | 65,536 | 53,933x | 5.05M | 65,536 | 33,199x | 1.62 |
| NWLP_CWB_CNB | 8.08M | 65,536 | 53,135x | 5.02M | 65,536 | 33,021x | 1.61 |
| WLP_MLWB | 7.49M | 65,536 | 49,248x | 4.49M | 65,536 | 29,556x | 1.67 |
| NWLP_MLWB_CNB | 7.42M | 65,536 | 48,802x | 4.49M | 65,536 | 29,515x | 1.65 |
| NWLP_MLWB_SNOMIN | 11.25M | 262,144 | 73,978x | 6.09M | 262,144 | 40,021x | 1.85 |

RTX 4070 laptop, NWLP_CWB_CNB: 0.98M at N=4,096 (6,459x).

## Step time (GB300, CUDA graph, ms per simulated day)

| Configuration | N=1 | N=1024 | N=65536 | relative to PP at 65536 |
|---|---|---|---|---|
| PP | 3.18 | 3.07 | 7.59 | 1.00 |
| WLP_CWB | 3.45 | 3.32 | 7.99 | 1.05 |
| NWLP_CWB_CNB | 3.55 | 3.39 | 8.11 | 1.07 |
| WLP_MLWB | 4.06 | 3.93 | 8.75 | 1.15 |
| NWLP_MLWB_CNB | 4.05 | 3.98 | 8.83 | 1.16 |
| NWLP_MLWB_SNOMIN | 5.76 | 5.63 | 11.17 | 1.47 |

## Season time, 65,536 fields (365 steps, GB300 CUDA graph)

- PP: 2.8 s
- WLP_CWB: 2.9 s
- NWLP_CWB_CNB: 3.0 s
- WLP_MLWB: 3.2 s
- NWLP_MLWB_CNB: 3.2 s
- NWLP_MLWB_SNOMIN: 4.1 s
