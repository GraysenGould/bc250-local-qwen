# Gemma 4 26B-A4B results

Reference results for the **M5 MacBook Air, 16 GiB RAM, 8-core GPU**, on AC power.
The runtime uses Q4 weights, Q8 KV storage, and SSD-backed expert caching.
The implementation is in commits [`ccfea77`](https://github.com/GraysenGould/local-inference/commit/ccfea77)
(fixed cache) and [`96cd709`](https://github.com/GraysenGould/local-inference/commit/96cd709)
(dynamic cache). The separate 32K run below uses the same runtime.

## Contents

- [Decode speed](#decode-speed)
- [Input processing: prefill and first-token latency](#input-processing-prefill-and-first-token-latency)
- [CPU versus GPU work](#cpu-versus-gpu-work)
- [Thermals and memory under load](#thermals-and-memory-under-load)
- [Context memory, including 256K](#context-memory-including-256k)
- [Maximum expert capacity and possible all-resident speed](#maximum-expert-capacity-and-possible-all-resident-speed)
- [Evidence and reproduction](#evidence-and-reproduction)

## Decode speed

![Measured fixed-cache and warm-machine decode speeds](charts/decode.png)

| Configuration | Expert capacity | Generated tokens | Decode tokens/s |
| --- | ---: | ---: | ---: |
| Fixed, 64 slots/layer | 6.006 GiB | 513 | **28.301** |
| Fixed, 85 slots/layer | 7.977 GiB | 513 | **30.176** |
| Dynamic, initial short probe | 9.290 GiB / 99 slots | 512 | **31.234** |
| Dynamic, same probe after warming | 9.290 GiB / 99 slots | 512 | **24.932** |

The fixed-cache comparison used one discarded warmup per configuration and a
complete answer that stopped normally. The initial/final dynamic probes used
identical 512-token output and held 99 slots throughout: throughput fell
**20.2% after warming**. Their deliberate output limit makes them thermal probes,
not complete-answer quality tests. The two comparisons were run separately;
do not attribute every difference across all four rows solely to cache capacity.

[Fixed-cache details and commands](README.md) · [Dynamic raw results](dynamic-thermal-v2/runs.json) · [Chart PDF](charts/decode.pdf)

## Input processing: prefill and first-token latency

![Measured prefill rates and processing time](charts/prefill.png)

| Actual input tokens | Prefill tokens/s | Prefill time | Time to first token | Subsequent decode tokens/s |
| ---: | ---: | ---: | ---: | ---: |
| 4,069 | **60.980** | 66.727 s | 68.193 s | 21.018 |
| 16,358 | **49.055** | 333.465 s | 335.226 s | 11.700 |
| **32,741** | **48.035** | **681.607 s** | **683.155 s** | **7.653** |

Prefill is the work required to process input before generating an answer.
These fresh-process measurements include lazy expert-file verification and
cache fills. Time to first token also includes tokenizer/runtime setup. The 4K and 16K
answers reached their normal end; the 32K probe stopped at its requested 128
output tokens. The 16K case began during the warm session, while the separate
32K run began near 39°C. This comparison combines input-length and thermal effects.

**32,741 input tokens is the largest completed real prompt in these tests.**
The real near-256K test was not run because of the expected duration. At the
measured 32K rate, 262,144 input tokens would take **about 91 minutes if the rate
stayed constant**. Five global-attention layers do increasing work as history
grows, with roughly quadratic total prompt attention work. A shrinking expert
cache can add SSD reads, and this Q8 implementation restores history to FP16
for attention. Actual full-context latency may therefore be longer.

[4K raw result](dynamic-thermal-v2-prefill-4k/result.json) · [16K raw result](dynamic-thermal-v2-prefill-16k/result.json) · [32K report and raw result](dynamic-prefill-32k/README.md) · [Chart PDF](charts/prefill.pdf)

### Progress during the 32K run

![Within-run prefill rate, expert capacity, and KV growth](dynamic-prefill-32k/prefill-progress.png)

[Progress chart PDF](dynamic-prefill-32k/prefill-progress.pdf)

## CPU versus GPU work

**The CPU is used, but the main model math runs on the GPU.**

| Processor | Work in this runtime |
| --- | --- |
| CPU | Tokenization, Metal command submission, reading GPU routing results, grouping tokens by expert, cache bookkeeping/resizing, and concurrent SSD reads |
| GPU (Metal) | Weight matrix operations, attention, expert selection scores, shared/routed expert calculations, and Q8 KV packing/unpacking |

During each layer of a 128-token prefill chunk, the runtime waits for GPU routing,
then the CPU groups token/expert pairs and schedules expert tiles. Expert reads
can overlap already-submitted GPU work. The CPU does not currently compute a
portion of the expert matrix multiplications.

![Machine-wide CPU and GPU activity during the 32K run](dynamic-prefill-32k/cpu-gpu-activity.png)

Across **656 sensor samples, 10–670 seconds after the first sensor sample**:

| Sensor | Mean |
| --- | ---: |
| CPU active time, averaged across cores | **15.6%** |
| GPU active time | **99.1%** |
| CPU reported power | **1.86 W** |
| GPU reported power | **6.71 W** |

These are machine-wide measurements, including other apps and the OS; they are
not process CPU utilization. Active time also does not measure arithmetic-unit
occupancy or distinguish useful computation from memory stalls.

**Effect on prefill:** CPU scheduling and unhidden reads can delay the GPU, but
this run shows little GPU idle time. Low aggregate CPU activity does not rule
out a serial CPU bottleneck, although the evidence suggests that adding CPU
threads alone is unlikely to produce a large gain. Moving some expert math to
the CPU would require a new implementation and a benchmark: extra parallel
compute could help, but CPU and GPU share memory bandwidth and the laptop's
thermal budget, so it could also slow prefill down.

For this runtime, profiling attention, Q8 history restoration, GPU kernels,
expert-read stalls, and thermal clock changes is a better next step before
choosing an optimization. No CPU-offload speedup has been measured.

Source inspection: upstream [prefill execution](https://github.com/drumih/turbo-fieldfare/blob/4c6db1e698ea861609109d4bc517410ff302af46/Sources/TurboFieldfare/Runtime/Inference/RealForwardRunner.swift),
[CPU expert grouping](https://github.com/drumih/turbo-fieldfare/blob/4c6db1e698ea861609109d4bc517410ff302af46/Sources/TurboFieldfare/Kernels/Prefill/MoE/PrefillMoEGrouping.swift),
and our [Q8 Metal implementation patch](../../gemma/patches/q8-kv-and-fixed-expert-cache.patch).
[Activity summary](dynamic-prefill-32k/activity-summary.json) · [Chart PDF](dynamic-prefill-32k/cpu-gpu-activity.pdf) · [Raw sensors](prefill-32k-sensors/sensors.jsonl)

## Thermals and memory under load

![CPU and GPU temperature, GPU clock, system RAM and swap over time](dynamic-thermal-v2/thermals.png)

| Observation | Recorded result |
| --- | ---: |
| Peak average CPU sensor | **89.2°C** |
| Peak average GPU sensor | **100.3°C** |
| GPU temperature during sustained prefill | Approximately 76–78°C |
| GPU clock during sustained prefill | Approximately 1.1–1.2 GHz |
| Peak system swap | 1.17 GiB; 0.74 GiB already used at start |
| Expert slots during longer probes | **79–99 per layer**, or **7.41–9.29 GiB** |
| Recorded session including setup and cooldown | 8.81 minutes |

The test was shortened when the requested duration changed to a couple of
minutes and the laptop was already warm. The active 16K case and final short
probe were completed, then inference and monitoring stopped. Sensors are
macmon averages, not the hottest individual core. The observed slowdown is
consistent with sustained thermal/power limits; page-cache and workload
history were not independently controlled. It is not an isolated throttling experiment.

[Detailed thermal report](dynamic-thermal-v2/README.md) · [Raw sensors](dynamic-thermal-v2/sensors.jsonl) · [Chart PDF](dynamic-thermal-v2/thermals.pdf)

## Context memory, including 256K

![Q8 context memory versus FP16 reference by context capacity](charts/kv-memory.png)

These are **buffer-capacity calculations**, not measured total process RAM.
Dynamic mode starts at 4K global KV capacity and grows in 4K increments.
Local attention retains its fixed 1,304-row rings. Figures include the scale
metadata required by Q8 quantization.

| Context capacity | Stored Q8 KV | Shared FP16 workspace | Total context memory |
| ---: | ---: | ---: | ---: |
| 4K | 0.174 GiB | 0.016 GiB | 0.189 GiB |
| 8K | 0.215 GiB | 0.031 GiB | 0.246 GiB |
| 32K | 0.464 GiB | 0.125 GiB | 0.589 GiB |
| 64K | 0.796 GiB | 0.250 GiB | 1.046 GiB |
| 128K | 1.460 GiB | 0.500 GiB | 1.960 GiB |
| **256K / 262,144 tokens** | **2.788 GiB** | **1.000 GiB** | **3.788 GiB** |

At 256K, common model weights add approximately **1.26 GiB**, bringing context
plus common weights to **5.05 GiB before expert caching and other runtime costs**.
The automatic runtime budget on this Mac is about **11.25 GiB**, leaving roughly
**5–5.6 GiB for experts** after the runtime allowance and temporary KV growth
allocations. macOS pressure can reduce this further. The budget includes model
memory; macOS and other apps need separate headroom.

The full-size KV allocation and GPU attention over 262,144 positions passed a
synthetic test. This verifies storage/addressing and that attention reads the
whole history; it does not establish real 256K prompt quality or throughput.

[Exact capacity data](charts/kv-memory.json) · [Implementation and memory policy](../../gemma/README.md) · [Chart PDF](charts/kv-memory.pdf)

## Maximum expert capacity and possible all-resident speed

**The runtime permits 128 slots per layer**, covering all 128 routed experts in
each of the 30 layers. The complete expert cache is **12.012 GiB** at the installed
Q4 precision. Dynamic mode uses this as a ceiling and chooses a lower capacity
when required by its budget or macOS pressure. Increasing RAM does not change
the fact that all eight selected experts per layer are already evaluated.

| Memory component with every expert resident | Short context (4K) | Full context (256K) |
| --- | ---: | ---: |
| All routed experts | 12.012 GiB | 12.012 GiB |
| Common weights | ~1.26 GiB | ~1.26 GiB |
| Q8 context plus attention workspace | 0.189 GiB | 3.788 GiB |
| **Subtotal before other runtime costs and macOS** | **~13.46 GiB** | **~17.06 GiB** |

We have **not measured all-128-resident throughput**. Our measured short-context
reference is 31.234 tokens/s initially and 24.932 after warming with 99 slots.
Cache hit rates and unhidden SSD time were not profiled, so these measurements
do not support a precise prediction of the gain from the remaining 29 slots.

An **optimistic bandwidth-only yardstick is about 70 tokens/s** at short context:

- Apple lists **153 GB/s** memory bandwidth for this chip. [Apple specifications](https://support.apple.com/en-ie/126320)
- Treat common weights (~1.354 GB) and eight active experts per layer (~0.806 GB)
  as read once per generated token: roughly **2.16 GB/token**.
- `153 GB/s ÷ 2.16 GB/token ≈ 70.8 tokens/s`.

This simplified calculation is **not a benchmark, an achievable-speed promise,
or a hard architectural ceiling**. It assumes ideal bandwidth use and excludes
extra KV/activation traffic, GPU quantization work, kernel/scheduling overhead,
and thermal limits. A real all-resident measurement on a machine with enough
RAM, or a compute/I/O profile, is needed for a useful practical prediction.
Long-context performance cannot be inferred from this short-context calculation.

## Evidence and reproduction

- [System and source hashes](dynamic-system.json)
- [39 passing focused tests](dynamic-tests.txt)
- [Model setup and launch commands](../../gemma/README.md)
- [Compact implementation handoff](../../gemma/HANDOFF.md)
- [Fixed-cache complete-answer measurements](README.md)
- [Dynamic measurement settings, output and sensors](dynamic-thermal-v2/README.md)

The earlier `dynamic-thermal` tuning attempt and the first cancelled 32K stage are labeled
and excluded. The charts reuse existing records; they do not imply repeated
trials or measurements at untested input lengths.

Regenerate the overview charts with the isolated plotting environment:

```sh
.venv-gemma-tools/bin/python gemma/plot_results.py
.venv-gemma-tools/bin/python gemma/plot_prefill_run.py dynamic-prefill-32k
.venv-gemma-tools/bin/python gemma/summarize_thermal.py dynamic-thermal-v2 --plot
```
