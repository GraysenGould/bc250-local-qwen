# Measured results

Medians of measured runs; per-configuration warmup excluded. Peak memory is MLX allocations, not whole-system RAM.

| Configuration | Prompt | Runs | Median tok/s | Peak GB | Exact target token match | Probe |
| --- | --- | ---: | ---: | ---: | --- | --- |
| alt-baseline-b0-qmm | prose | 1 | 22.71 | 5.94 | 1/1 | not scored |
| alt-baseline-b0-qmm | code | 1 | 23.17 | 5.99 | 1/1 | PASS: 7 cases + non-mutation |
| alt-baseline-b0-qmm | json | 1 | 23.82 | 6.01 | 1/1 | PASS |
| alt-adaptive-b4-qmm | prose | 1 | 26.97 | 5.94 | 1/1 | not scored |
| alt-adaptive-b4-qmm | code | 1 | 38.22 | 5.99 | 0/1 | PASS: 7 cases + non-mutation |
| alt-adaptive-b4-qmm | json | 1 | 41.95 | 6.01 | 1/1 | PASS |
| alt-adaptive-b16-qmm | prose | 1 | 25.21 | 5.97 | 0/1 | not scored |
| alt-adaptive-b16-qmm | code | 1 | 40.39 | 5.99 | 0/1 | PASS: 7 cases + non-mutation |
| alt-adaptive-b16-qmm | json | 1 | 105.52 | 6.01 | 1/1 | PASS |
| alt-adaptive-b4 | prose | 1 | 30.13 | 5.94 | 0/1 | not scored |
| alt-adaptive-b4 | code | 1 | 43.71 | 5.99 | 0/1 | PASS: 7 cases + non-mutation |
| alt-adaptive-b4 | json | 1 | 49.44 | 6.01 | 1/1 | PASS |
| alt-adaptive-b16 | prose | 1 | 28.87 | 5.98 | 1/1 | not scored |
| alt-adaptive-b16 | code | 1 | 44.46 | 6.01 | 0/1 | PASS: 7 cases + non-mutation |
| alt-adaptive-b16 | json | 1 | 75.69 | 6.01 | 1/1 | PASS |
