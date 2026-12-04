| Configuration | Matched tasks | Passes | Decode tok/s | vs AR | Completion tok/s | Relative score loss | ≤10% loss |
|---|---:|---:|---:|---:|---:|---:|---|
| ar | 16 | 14 | 51.08 | 1.00× | 40.84 | 0.0% | PASS |
| dflash-b4-strict | 16 | 14 | 74.06 | 1.45× | 53.50 | 0.0% | PASS |
| dflash-b4-gap0.5 | 16 | 14 | 75.15 | 1.47× | 54.86 | 0.0% | PASS |
| dflash-b4-gap1 | 16 | 15 | 74.30 | 1.45× | 54.68 | -7.1% | PASS |
| dflash-b4-gap2 | 16 | 14 | 75.37 | 1.48× | 55.17 | 0.0% | PASS |
| mtp-b2-strict | 16 | 14 | 69.77 | 1.37× | 51.39 | 0.0% | PASS |
| mtp-b2-gap0.5 | 16 | 14 | 69.85 | 1.37× | 51.33 | 0.0% | PASS |
| mtp-b2-gap1 | 16 | 13 | 69.91 | 1.37× | 51.32 | 7.1% | PASS |
| mtp-b2-gap2 | 16 | 12 | 70.52 | 1.38× | 51.66 | 14.3% | FAIL |
| mtp-b2-gap4 | 16 | 12 | 70.49 | 1.38× | 50.82 | 14.3% | FAIL |
| dflash-b4-gap4 | 16 | 13 | 75.50 | 1.48× | 55.25 | 7.1% | PASS |
