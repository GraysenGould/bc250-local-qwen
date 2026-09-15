# Dynamic Gemma: prefill and sustained thermal test

## Measurements

| Stage | Input tokens | Prefill seconds | Prefill tokens/s | TTFT seconds | Decode tokens/s | Peak private footprint GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [baseline](../dynamic-thermal-v2-baseline/result.json) | 61 | 5.81 | 10.51 | 7.27 | 31.23 | 9.11 |
| [prefill-4k](../dynamic-thermal-v2-prefill-4k/result.json) | 4,069 | 66.73 | 60.98 | 68.19 | 21.02 | 9.36 |
| [prefill-16k](../dynamic-thermal-v2-prefill-16k/result.json) | 16,358 | 333.46 | 49.05 | 335.23 | 11.70 | 9.40 |
| [final-probe](../dynamic-thermal-v2-final-probe/result.json) | 61 | 5.91 | 10.31 | 7.35 | 24.93 | 9.11 |

Prefill includes lazy expert-file verification and cache fills in each fresh process. TTFT includes tokenizer/runtime setup. Decode token limits are deliberate for these load probes; truncated answers are not quality-benchmark results. Peak private footprint excludes clean mapped common weights. Context capacity was 262,144, Q8 KV, dynamic expert cache with a 128-slot ceiling, 128-token prefill chunks, and the automatic runtime budget.

## Thermal observations

- Maximum sampled average CPU temperature: **89.2°C**; GPU: **100.3°C**.
- Swap: 0.74 GiB at start; 1.17 GiB peak.
- These are macmon average sensors, not the hottest individual core. The machine is fanless. Input length, expert routing, page-cache state, and thermal conditions all affect speed.

Full-context allocation and GPU attention were separately tested at all 262,144 positions. That synthetic test is not a real 256K prompt or a long-context quality evaluation. The table above states the actual prompt-processing limits reached during this bounded test.

Raw evidence: [sensors](sensors.jsonl), [run metadata](runs.json), [session](session.json).

## Duration and interpretation

Recorded 8.81 minutes including setup, prompt probes, final decode, and cooldown. The original 30-minute request was shortened when the user clarified that only a couple of minutes of warmup was wanted; the machine was already warm, so the active 16K case was completed and the remaining ladder was stopped.

The 32K launch was cancelled before a completed measurement. The separate `dynamic-thermal` folder is an early controller-tuning attempt and is excluded.

The identical short prompt/output slowed from **31.234 to 24.932 decode tokens/s (20.2%)**. Both held 99 expert slots throughout. The GPU clock dropped from the early burst and settled around 1.1–1.2 GHz during the long prefill. This is consistent with sustained thermal/power limits; page-cache and workload history were not independently controlled.

## Why a full-context prompt can take over an hour

The 16K probe averaged 49.055 input tokens/s. At that constant rate, 262,144 tokens would take about **89 minutes** before the answer starts. The five global-attention layers attend over growing histories, so their aggregate prompt work grows roughly quadratically with length. The local-attention layers keep bounded windows. Shrinking expert capacity can increase SSD misses, and the current Q8 implementation dequantizes stored history for the existing attention kernels. Memory fit therefore does not imply low latency.

The full real-prompt validation was declined by the user. **16,358 input tokens is the largest completed real input here.** Full-size KV allocation and attention were tested synthetically, with 39 focused tests passing.

![Temperature, clock, and memory trace](thermals.png)

[Download chart PDF](thermals.pdf)
