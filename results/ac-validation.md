# Measured results

Medians of measured runs; per-configuration warmup excluded. Peak memory is MLX allocations, not whole-system RAM.

| Configuration | Prompt | Runs | Median tok/s | Peak GB | Exact target token match | Probe |
| --- | --- | ---: | ---: | ---: | --- | --- |
| baseline | prose | 3 | 19.04 | 6.13 | 3/3 | not scored |
| baseline | code | 3 | 19.40 | 6.19 | 3/3 | PASS: 7 cases + non-mutation |
| baseline | json | 3 | 20.52 | 6.19 | 3/3 | PASS |
| lossy-mtp-q4-b3-gap1.0 | prose | 3 | 27.03 | 6.37 | 0/3 | not scored |
| lossy-mtp-q4-b3-gap1.0 | code | 3 | 30.31 | 6.39 | 0/3 | PASS: 7 cases + non-mutation |
| lossy-mtp-q4-b3-gap1.0 | json | 3 | 34.13 | 6.33 | 3/3 | PASS |
| mtp-bf16-b3 | prose | 3 | 20.67 | 6.72 | 3/3 | not scored |
| mtp-bf16-b3 | code | 3 | 26.04 | 6.73 | 3/3 | PASS: 7 cases + non-mutation |
| mtp-bf16-b3 | json | 3 | 29.87 | 6.68 | 3/3 | PASS |
| mtp-q4-b2 | prose | 3 | 25.14 | 6.27 | 3/3 | not scored |
| mtp-q4-b2 | code | 3 | 26.40 | 6.32 | 3/3 | PASS: 7 cases + non-mutation |
| mtp-q4-b2 | json | 3 | 29.21 | 6.33 | 3/3 | PASS |
| mtp-q4-b3 | prose | 3 | 23.11 | 6.37 | 3/3 | not scored |
| mtp-q4-b3 | code | 3 | 28.59 | 6.39 | 3/3 | PASS: 7 cases + non-mutation |
| mtp-q4-b3 | json | 3 | 33.88 | 6.33 | 3/3 | PASS |
| mtp-q4-b2-v32768 | prose | 3 | 26.19 | 6.35 | 3/3 | not scored |
| mtp-q4-b2-v32768 | code | 3 | 28.11 | 6.40 | 3/3 | PASS: 7 cases + non-mutation |
| mtp-q4-b2-v32768 | json | 3 | 30.68 | 6.41 | 3/3 | PASS |
