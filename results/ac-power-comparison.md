# Battery vs AC power

Decode tok/s medians of three runs per condition. Same prompts, greedy decoding, thinking off, 768-token ceiling, excluded warmups and configuration order. Runs are sequential, not a temperature-controlled crossover: differences cannot be attributed solely to the charger.

| Configuration | Prompt | Battery tok/s | AC tok/s | Change | AC range | Same tokens as battery |
| --- | --- | ---: | ---: | ---: | --- | --- |
| baseline | prose | 23.30 | 19.04 | -18.3% | 18.93–26.48 | 3/3 |
| baseline | code | 22.83 | 19.40 | -15.0% | 19.27–25.99 | 3/3 |
| baseline | json | 23.23 | 20.52 | -11.7% | 20.29–26.08 | 3/3 |
| lossy-mtp-q4-b3-gap1.0 | prose | 27.34 | 27.03 | -1.1% | 23.98–39.07 | 3/3 |
| lossy-mtp-q4-b3-gap1.0 | code | 33.44 | 30.31 | -9.4% | 29.65–47.34 | 3/3 |
| lossy-mtp-q4-b3-gap1.0 | json | 37.84 | 34.13 | -9.8% | 32.38–51.96 | 3/3 |
| mtp-bf16-b3 | prose | 24.44 | 20.67 | -15.4% | 20.01–33.11 | 3/3 |
| mtp-bf16-b3 | code | 31.17 | 26.04 | -16.5% | 25.47–41.80 | 3/3 |
| mtp-bf16-b3 | json | 36.03 | 29.87 | -17.1% | 29.35–47.42 | 3/3 |
| mtp-q4-b2 | prose | 28.43 | 25.14 | -11.6% | 25.01–39.34 | 3/3 |
| mtp-q4-b2 | code | 29.59 | 26.40 | -10.8% | 25.94–41.23 | 3/3 |
| mtp-q4-b2 | json | 32.55 | 29.21 | -10.3% | 28.49–43.96 | 3/3 |
| mtp-q4-b3 | prose | 25.94 | 23.11 | -10.9% | 21.33–33.72 | 3/3 |
| mtp-q4-b3 | code | 32.02 | 28.59 | -10.7% | 26.09–40.45 | 3/3 |
| mtp-q4-b3 | json | 37.94 | 33.88 | -10.7% | 31.98–46.92 | 3/3 |
| mtp-q4-b2-v32768 | prose | 28.74 | 26.19 | -8.9% | 25.70–36.30 | 3/3 |
| mtp-q4-b2-v32768 | code | 30.90 | 28.11 | -9.0% | 27.62–35.93 | 3/3 |
| mtp-q4-b2-v32768 | json | 33.57 | 30.68 | -8.6% | 29.89–36.03 | 3/3 |
| alt-baseline-b0 | prose | 26.85 | 19.01 | -29.2% | 18.80–19.17 | 3/3 |
| alt-baseline-b0 | code | 25.26 | 18.82 | -25.5% | 18.43–18.84 | 3/3 |
| alt-baseline-b0 | json | 22.45 | 18.87 | -16.0% | 18.68–18.98 | 3/3 |
| alt-adaptive-b16 | prose | 21.36 | 18.63 | -12.8% | 18.22–18.78 | 3/3 |
| alt-adaptive-b16 | code | 34.11 | 29.79 | -12.7% | 29.58–30.13 | 3/3 |
| alt-adaptive-b16 | json | 62.33 | 55.80 | -10.5% | 54.68–55.95 | 3/3 |

## Source files

- Battery: `results/final-validation.jsonl`; AC: `results/ac-validation.jsonl`.
- Battery: `results/dflash-final-validation.jsonl`; AC: `results/dflash-ac-validation.jsonl`.
