# Paired lossy HumanEval results

**PAUSED / PARTIAL:** user stopped the planned 100-task test. HumanEval/36 has
two unmatched saved rows (AR passed; gap1 failed); both are excluded here because
the strict row was interrupted. See README for the full pause/resume context.

46 tasks complete in every condition; baseline `strict`. 140 total rows loaded. Unpaired rows excluded.

Custom chat-adapted HumanEval, one greedy completion per task, original tests. Decode TPS = total tokens / total measured decode time; end-to-end speedup = baseline total generation wall time / candidate total generation wall time. Both include failed outputs; tests/warmup/model loading excluded. Natural EOS means output lengths can differ. Bootstrap intervals are paired, empirical and exploratory.

| Policy | Pass / N | Score | Relative score change | 95% paired bootstrap interval | Decode tok/s | Decode speedup | End-to-end speedup | Mean tokens | Lossy tokens |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| gap1 | 41/46 | 89.13% | +7.89% | [+0.00%, +19.44%] | 48.80 | 1.137× | 1.128× | 233.1 | 139 |
| ar | 35/46 | 76.09% | -7.89% | [-17.50%, +0.00%] | 19.61 | 0.457× | 0.509× | 223.7 | 0 |
| strict | 38/46 | 82.61% | +0.00% | [+0.00%, +0.00%] | 42.93 | 1.000× | 1.000× | 234.5 | 0 |

## Diagnostics

```json
{
  "gap1": {
    "n": 46,
    "passed": 41,
    "score": 0.8913043478260869,
    "relative_score_change": 7.8947368421052655,
    "ci95_relative": [
      0.0,
      19.444444444444443
    ],
    "decode_tps": 48.79696825944623,
    "e2e_speedup": 1.1279499053451656,
    "e2e_speedup_ci95": [
      1.0106682134187062,
      1.2650753472139857
    ],
    "median_decode_tps": 49.74080118665883,
    "regressions": [],
    "fixes": [
      "HumanEval/123",
      "HumanEval/149",
      "HumanEval/67"
    ],
    "changed_outputs": 37,
    "truncated": 2,
    "peak_gb": 6.416522934,
    "relaxed_tokens": 139,
    "total_wall": 253.9448928340007
  },
  "ar": {
    "n": 46,
    "passed": 35,
    "score": 0.7608695652173914,
    "relative_score_change": -7.8947368421052655,
    "ci95_relative": [
      -17.500000000000004,
      0.0
    ],
    "decode_tps": 19.610910038676675,
    "e2e_speedup": 0.5092663452397607,
    "e2e_speedup_ci95": [
      0.45018818598878013,
      0.5806970714915409
    ],
    "median_decode_tps": 19.133285695802385,
    "regressions": [
      "HumanEval/103",
      "HumanEval/138",
      "HumanEval/46"
    ],
    "fixes": [],
    "changed_outputs": 16,
    "truncated": 3,
    "peak_gb": 6.401512786,
    "relaxed_tokens": 0,
    "total_wall": 562.450514377002
  },
  "strict": {
    "n": 46,
    "passed": 38,
    "score": 0.8260869565217391,
    "relative_score_change": 0.0,
    "ci95_relative": [
      0.0,
      0.0
    ],
    "decode_tps": 42.92805783721783,
    "e2e_speedup": 1.0,
    "e2e_speedup_ci95": [
      1.0,
      1.0
    ],
    "median_decode_tps": 45.449317264586114,
    "regressions": [],
    "fixes": [],
    "changed_outputs": 0,
    "truncated": 3,
    "peak_gb": 6.41634031,
    "relaxed_tokens": 0,
    "total_wall": 286.4371178349993
  }
}
```

Score retention on this set is not a guarantee on SWE-bench, longer contexts, sampling, or unseen workloads. A bootstrap interval on a small/adaptive study does not establish broad non-inferiority.
