# Measured results

Medians of measured runs; per-configuration warmup excluded. Peak memory is MLX allocations, not whole-system RAM.

| Configuration | Prompt | Runs | Median tok/s | Peak GB | Exact target token match | Probe |
| --- | --- | ---: | ---: | ---: | --- | --- |
| alt-baseline-b0 | prose | 1 | 26.76 | 5.94 | 1/1 | not scored |
| alt-baseline-b0 | code | 1 | 26.59 | 5.99 | 1/1 | unscored: incomplete/invalid code |
| alt-adaptive-b4 | prose | 1 | 36.13 | 5.94 | 0/1 | not scored |
| alt-adaptive-b4 | code | 1 | 46.13 | 5.99 | 0/1 | unscored: incomplete/invalid code |
| alt-adaptive-b8 | prose | 1 | 30.23 | 5.94 | 0/1 | not scored |
| alt-adaptive-b8 | code | 1 | 39.35 | 5.99 | 0/1 | unscored: incomplete/invalid code |
| alt-adaptive-b16 | prose | 1 | 31.42 | 5.98 | 1/1 | not scored |
| alt-adaptive-b16 | code | 1 | 42.78 | 5.99 | 0/1 | unscored: incomplete/invalid code |
| alt-dflash-b4 | prose | 1 | 31.74 | 5.94 | 0/1 | not scored |
| alt-dflash-b4 | code | 1 | 43.51 | 5.99 | 0/1 | unscored: incomplete/invalid code |
| alt-dflash-b8 | prose | 1 | 18.64 | 5.94 | 0/1 | not scored |
| alt-dflash-b8 | code | 1 | 31.29 | 5.99 | 0/1 | unscored: incomplete/invalid code |
| alt-dflash-b16 | prose | 1 | 15.05 | 5.98 | 1/1 | not scored |
| alt-dflash-b16 | code | 1 | 30.55 | 6.00 | 0/1 | unscored: incomplete/invalid code |
