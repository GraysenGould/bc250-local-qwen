# Repeated workloads by prompt

Three repetitions per prompt and configuration, 768-token cap, thinking off and greedy. Decode and completion rates are ratios of totals. Loading and warmup excluded.

| Policy | Prompt | Decode tok/s | Completion tok/s | Mean request seconds | Truncated / 3 |
|---|---|---:|---:|---:|---:|
| ar | code | 51.11 | 48.15 | 10.800 | 0 |
| ar | json | 51.18 | 38.45 | 2.523 | 0 |
| ar | prose | 51.39 | 40.10 | 2.444 | 0 |
| dflash-b4-gap1 | code | 70.44 | 63.85 | 7.111 | 0 |
| dflash-b4-gap1 | json | 75.40 | 49.67 | 1.953 | 0 |
| dflash-b4-gap1 | prose | 43.73 | 34.84 | 2.784 | 0 |
| dflash-b4-gap2 | code | 71.50 | 63.42 | 5.882 | 0 |
| dflash-b4-gap2 | json | 75.59 | 49.76 | 1.949 | 0 |
| dflash-b4-gap2 | prose | 53.05 | 39.85 | 2.283 | 0 |
| dflash-b4-strict | code | 69.03 | 63.42 | 8.199 | 0 |
| dflash-b4-strict | json | 75.37 | 49.63 | 1.955 | 0 |
| dflash-b4-strict | prose | 41.86 | 33.71 | 2.907 | 0 |
