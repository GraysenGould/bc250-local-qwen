# 32K input prefill measurement

The run successfully processed **32,741 input tokens** and then
generated the requested 128 output tokens. Exit code: **0**.

| Metric | Result |
| --- | ---: |
| Prefill throughput | **48.035 input tokens/s** |
| Prefill time | **681.607 seconds** (11 min 21.6 s) |
| Time to first token, including setup | **683.155 seconds** |
| Setup | 1.546 seconds |
| Subsequent decode | **7.653 tokens/s** over 128 output tokens |
| Total process wall time | 700.371 seconds |
| Peak sampled private footprint | 9.118 GiB |
| Peak average CPU / GPU sensors | 87.3°C / 99.1°C |

Settings match the prior dynamic tests: Q8 KV, 262,144 configured context limit,
128-slot expert-cache ceiling, automatic memory budget, LFU, 128-token prefill
chunks, RDADVISE off, temperature 0.2, top-k 64, top-p 0.95, seed 20260721.
The larger configured limit reserves room for output; it does not mean that
262K input tokens were processed. KV storage grew incrementally. The 128 output
tokens crossed the 32K allocation boundary, exercising growth into 36K capacity.

This was one fresh-process run on AC power, starting near 39°C. The earlier
16K probe began during the already-warm thermal session, so these results are
not a controlled comparison of context length alone. Private footprint excludes
clean mapped common weights. The answer was intentionally limited to 128 tokens;
it is not a complete-answer quality benchmark.

## Within-run behavior

![Prefill rate, expert-cache capacity, and growing KV memory](prefill-progress.png)

The rate curve uses a trailing window of up to five progress reports (roughly
30 seconds). Initial points include lazy expert verification and cache fills.
Expert capacity is allocated capacity, not a measurement of physical residency.
The controller used 75–99 slots per layer (7.038–9.290 GiB), responding to
memory pressure as well as growing KV allocations.

[Chart PDF](prefill-progress.pdf) · [Chart data](prefill-progress.json)

## CPU and GPU activity

![Machine-wide CPU and GPU activity](cpu-gpu-activity.png)

In the interior 10–670-second sensor window, mean CPU activity was 15.6%
across cores and GPU activity was 99.1%. These machine-wide readings include
other apps and the OS. GPU active time does not distinguish arithmetic work
from memory stalls. See [CPU work and performance implications](../RESULTS.md#cpu-versus-gpu-work).

[Chart PDF](cpu-gpu-activity.pdf) · [Activity summary](activity-summary.json)

## Raw evidence

- [Exact command, timings, memory statistics and prompt hash](result.json)
- [Runtime log and complete timing footer](stderr.txt)
- [Generated output](stdout.txt)
- [Per-process memory samples](samples.json)
- [Temperature, clocks, RAM and swap samples](../prefill-32k-sensors/sensors.jsonl)
- [Sensor summary](sensor-summary.json)
- [Frozen source-archive prompt](../prefill-prompts/32768.json)

```text
[stop=maxTokens prefill=32741tok new=128tok decode=16.73s tok/s=7.653]
```

At this measured prefill rate, 262,144 input tokens would take approximately
**91 minutes if the rate stayed constant**. This is arithmetic, not a full-context
measurement; growing global attention and more SSD misses may increase latency.
The real near-256K validation remains unrun at the user's request.
