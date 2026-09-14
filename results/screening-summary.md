# Measured results

Medians of measured runs; per-configuration warmup excluded. Peak memory is MLX allocations, not whole-system RAM.

| Configuration | Prompt | Runs | Median tok/s | Peak GB | Exact target token match | Probe |
| --- | --- | ---: | ---: | ---: | --- | --- |
| baseline | prose | 1 | 26.65 | 6.13 | 1/1 | not scored |
| baseline | code | 1 | 26.48 | 6.19 | 1/1 | unscored: incomplete/invalid code |
| mtp-bf16-b3 | prose | 1 | 34.72 | 6.72 | 1/1 | not scored |
| mtp-bf16-b3 | code | 1 | 41.56 | 6.73 | 1/1 | unscored: incomplete/invalid code |
| mtp-q4-b2 | prose | 1 | 39.63 | 6.27 | 1/1 | not scored |
| mtp-q4-b2 | code | 1 | 40.34 | 6.32 | 1/1 | unscored: incomplete/invalid code |
| mtp-q4-b3 | prose | 1 | 37.34 | 6.37 | 1/1 | not scored |
| mtp-q4-b3 | code | 1 | 43.75 | 6.38 | 1/1 | unscored: incomplete/invalid code |
| mtp-q4-b4 | prose | 1 | 31.56 | 6.47 | 1/1 | not scored |
| mtp-q4-b4 | code | 1 | 39.48 | 6.48 | 1/1 | unscored: incomplete/invalid code |
| mtp-q8-b3 | prose | 1 | 35.20 | 6.49 | 1/1 | not scored |
| mtp-q8-b3 | code | 1 | 42.46 | 6.50 | 1/1 | unscored: incomplete/invalid code |
| dflash-q4-b4 | prose | 1 | 31.13 | 7.07 | 1/1 | not scored |
| dflash-q4-b4 | code | 1 | 44.42 | 7.09 | 1/1 | unscored: incomplete/invalid code |
| dflash-q4-b8 | prose | 1 | 29.51 | 7.27 | 1/1 | not scored |
| dflash-q4-b8 | code | 1 | 29.94 | 7.50 | 1/1 | unscored: incomplete/invalid code |
| mtp-q4-b2-v16384 | prose | 1 | 38.34 | 6.31 | 1/1 | not scored |
| mtp-q4-b2-v16384 | code | 1 | 38.94 | 6.36 | 1/1 | unscored: incomplete/invalid code |
| mtp-q4-b2-v32768 | prose | 1 | 42.48 | 6.35 | 1/1 | not scored |
| mtp-q4-b2-v32768 | code | 1 | 40.90 | 6.40 | 1/1 | unscored: incomplete/invalid code |
| mtp-q4-b2-v65536 | prose | 1 | 41.68 | 6.42 | 1/1 | not scored |
| mtp-q4-b2-v65536 | code | 1 | 41.94 | 6.48 | 1/1 | unscored: incomplete/invalid code |
| mtp-q4-b3-v32768 | prose | 1 | 38.55 | 6.44 | 1/1 | not scored |
| mtp-q4-b3-v32768 | code | 1 | 42.95 | 6.45 | 1/1 | unscored: incomplete/invalid code |
| mtp-q4-b3-v65536 | prose | 1 | 38.75 | 6.52 | 1/1 | not scored |
| mtp-q4-b3-v65536 | code | 1 | 43.52 | 6.53 | 1/1 | unscored: incomplete/invalid code |
| lossy-mtp-q4-b4-gap0.0 | prose | 1 | 28.85 | 6.47 | 1/1 | not scored |
| lossy-mtp-q4-b4-gap0.0 | code | 1 | 36.39 | 6.48 | 1/1 | unscored: incomplete/invalid code |
