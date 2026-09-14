# Paired lossy HumanEval results

48 tasks complete in every condition; baseline `ar`. 144 total rows loaded. Unpaired rows excluded.

Custom chat-adapted HumanEval, one greedy completion per task, original tests. Decode TPS = total tokens / total measured decode time; end-to-end speedup = baseline total generation wall time / candidate total generation wall time. Both include failed outputs; tests/warmup/model loading excluded. Natural EOS means output lengths can differ. Bootstrap intervals are paired, empirical and exploratory.

| Policy | Pass / N | Score | Relative score change | 95% paired bootstrap interval | Decode tok/s | Decode speedup | End-to-end speedup | Mean tokens | Lossy tokens |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| asd8 | 34/48 | 70.83% | -17.07% | [-30.23%, -4.76%] | 47.06 | 2.325× | 1.893× | 209.1 | 163 |
| ar | 41/48 | 85.42% | +0.00% | [+0.00%, +0.00%] | 20.24 | 1.000× | 1.000× | 180.8 | 0 |
| strict | 40/48 | 83.33% | -2.44% | [-10.53%, +5.41%] | 40.32 | 1.992× | 1.818× | 187.9 | 0 |

## Diagnostics

```json
{
  "asd8": {
    "n": 48,
    "passed": 34,
    "score": 0.7083333333333334,
    "relative_score_change": -17.07317073170732,
    "ci95_relative": [
      -30.23255813953488,
      -4.761904761904767
    ],
    "decode_tps": 47.05700009187989,
    "e2e_speedup": 1.892975767521352,
    "e2e_speedup_ci95": [
      1.6556630484944344,
      2.1516203640257907
    ],
    "median_decode_tps": 54.03144965821994,
    "regressions": [
      "HumanEval/124",
      "HumanEval/125",
      "HumanEval/127",
      "HumanEval/134",
      "HumanEval/161",
      "HumanEval/39",
      "HumanEval/90",
      "HumanEval/99"
    ],
    "fixes": [
      "HumanEval/76"
    ],
    "changed_outputs": 40,
    "truncated": 1,
    "peak_gb": 6.400037876,
    "relaxed_tokens": 163,
    "total_wall": 244.87220024900216
  },
  "ar": {
    "n": 48,
    "passed": 41,
    "score": 0.8541666666666666,
    "relative_score_change": 0.0,
    "ci95_relative": [
      0.0,
      0.0
    ],
    "decode_tps": 20.240930347276304,
    "e2e_speedup": 1.0,
    "e2e_speedup_ci95": [
      1.0,
      1.0
    ],
    "median_decode_tps": 19.888306889541916,
    "regressions": [],
    "fixes": [],
    "changed_outputs": 0,
    "truncated": 1,
    "peak_gb": 6.391121852,
    "relaxed_tokens": 0,
    "total_wall": 463.5371412109971
  },
  "strict": {
    "n": 48,
    "passed": 40,
    "score": 0.8333333333333334,
    "relative_score_change": -2.4390243902439046,
    "ci95_relative": [
      -10.526315789473683,
      5.405405405405395
    ],
    "decode_tps": 40.32481257300822,
    "e2e_speedup": 1.818091746647263,
    "e2e_speedup_ci95": [
      1.5796978548113303,
      2.059203005850493
    ],
    "median_decode_tps": 47.895414244750455,
    "regressions": [
      "HumanEval/127",
      "HumanEval/65"
    ],
    "fixes": [
      "HumanEval/76"
    ],
    "changed_outputs": 16,
    "truncated": 1,
    "peak_gb": 6.400037876,
    "relaxed_tokens": 0,
    "total_wall": 254.9580581209966
  }
}
```

Score retention on this set is not a guarantee on SWE-bench, longer contexts, sampling, or unseen workloads. A bootstrap interval on a small/adaptive study does not establish broad non-inferiority.
