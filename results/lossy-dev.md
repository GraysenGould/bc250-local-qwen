# Paired lossy HumanEval results

16 tasks complete in every condition; baseline `ar`. 80 total rows loaded. Unpaired rows excluded.

Custom chat-adapted HumanEval, one greedy completion per task, original tests. Decode TPS = total tokens / total measured decode time; end-to-end speedup = baseline total generation wall time / candidate total generation wall time. Both include failed outputs; tests/warmup/model loading excluded. Natural EOS means output lengths can differ. Bootstrap intervals are paired, empirical and exploratory.

| Policy | Pass / N | Score | Relative score change | 95% paired bootstrap interval | Decode tok/s | Decode speedup | End-to-end speedup | Mean tokens | Lossy tokens |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gap2 | 15/16 | 93.75% | +7.14% | [-13.33%, +36.36%] | 63.83 | 2.659× | 2.099× | 226.9 | 45 |
| ar | 14/16 | 87.50% | +0.00% | [+0.00%, +0.00%] | 24.00 | 1.000× | 1.000× | 190.8 | 0 |
| asd8 | 14/16 | 87.50% | +0.00% | [-20.00%, +25.00%] | 62.69 | 2.612× | 2.311× | 198.4 | 45 |
| strict | 14/16 | 87.50% | +0.00% | [+0.00%, +0.00%] | 57.35 | 2.389× | 2.170× | 195.8 | 0 |
| gap1 | 14/16 | 87.50% | +0.00% | [+0.00%, +0.00%] | 62.94 | 2.622× | 2.151× | 215.2 | 30 |

## Diagnostics

```json
{
  "gap2": {
    "n": 16,
    "passed": 15,
    "score": 0.9375,
    "relative_score_change": 7.14285714285714,
    "ci95_relative": [
      -13.33333333333333,
      36.36363636363635
    ],
    "decode_tps": 63.834497241944106,
    "e2e_speedup": 2.0986772223933987,
    "median_decode_tps": 64.06108502052982,
    "regressions": [
      "HumanEval/10"
    ],
    "fixes": [
      "HumanEval/142",
      "HumanEval/155"
    ],
    "changed_outputs": 11,
    "truncated": 0,
    "peak_gb": 6.347739046,
    "relaxed_tokens": 45,
    "total_wall": 65.7356506260021
  },
  "ar": {
    "n": 16,
    "passed": 14,
    "score": 0.875,
    "relative_score_change": 0.0,
    "ci95_relative": [
      0.0,
      0.0
    ],
    "decode_tps": 24.002725858268494,
    "e2e_speedup": 1.0,
    "median_decode_tps": 22.745249205518405,
    "regressions": [],
    "fixes": [],
    "changed_outputs": 0,
    "truncated": 0,
    "peak_gb": 6.334631842,
    "relaxed_tokens": 0,
    "total_wall": 137.95791266800097
  },
  "asd8": {
    "n": 16,
    "passed": 14,
    "score": 0.875,
    "relative_score_change": 0.0,
    "ci95_relative": [
      -19.999999999999996,
      25.0
    ],
    "decode_tps": 62.68823020759734,
    "e2e_speedup": 2.310668962861902,
    "median_decode_tps": 61.63138506697088,
    "regressions": [
      "HumanEval/10"
    ],
    "fixes": [
      "HumanEval/155"
    ],
    "changed_outputs": 10,
    "truncated": 0,
    "peak_gb": 6.347739046,
    "relaxed_tokens": 45,
    "total_wall": 59.70474995999939
  },
  "strict": {
    "n": 16,
    "passed": 14,
    "score": 0.875,
    "relative_score_change": 0.0,
    "ci95_relative": [
      0.0,
      0.0
    ],
    "decode_tps": 57.351037255086965,
    "e2e_speedup": 2.1698140616154142,
    "median_decode_tps": 55.172513275194405,
    "regressions": [],
    "fixes": [],
    "changed_outputs": 3,
    "truncated": 0,
    "peak_gb": 6.347739046,
    "relaxed_tokens": 0,
    "total_wall": 63.58052291600143
  },
  "gap1": {
    "n": 16,
    "passed": 14,
    "score": 0.875,
    "relative_score_change": 0.0,
    "ci95_relative": [
      0.0,
      0.0
    ],
    "decode_tps": 62.941734282763946,
    "e2e_speedup": 2.1511002607114063,
    "median_decode_tps": 62.47983552651593,
    "regressions": [],
    "fixes": [],
    "changed_outputs": 10,
    "truncated": 0,
    "peak_gb": 6.347905974,
    "relaxed_tokens": 30,
    "total_wall": 64.13365066599727
  }
}
```

Score retention on this set is not a guarantee on SWE-bench, longer contexts, sampling, or unseen workloads. A bootstrap interval on a small/adaptive study does not establish broad non-inferiority.
