# Measured results

Medians of measured runs; per-configuration warmup excluded. Peak memory is MLX allocations, not whole-system RAM.

| Configuration | Prompt | Runs | Median tok/s | Peak GB | Exact target token match | Probe |
| --- | --- | ---: | ---: | ---: | --- | --- |
| alt-baseline-b0 | prose | 3 | 26.85 | 5.94 | 3/3 | not scored |
| alt-baseline-b0 | code | 3 | 25.26 | 5.99 | 3/3 | PASS: 7 cases + non-mutation |
| alt-baseline-b0 | json | 3 | 22.45 | 6.01 | 3/3 | PASS |
| alt-adaptive-b16 | prose | 3 | 21.36 | 5.98 | 3/3 | not scored |
| alt-adaptive-b16 | code | 3 | 34.11 | 6.01 | 0/3 | PASS: 7 cases + non-mutation |
| alt-adaptive-b16 | json | 3 | 62.33 | 6.01 | 3/3 | PASS |
