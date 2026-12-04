# Qwen3.5-9B batching profile — 2026-09-28

The dominant bottleneck is execution of quantized weight-matrix operations on
the BC-250 Vulkan backend. Eight-request decoding reaches 1.86× the throughput
of one request, not 4×. The shortfall persists when prefill is excluded.

## Controlled measurements

Same Qwen3.5-9B Q4_K_M model, full Vulkan offload, 4,096-token context per slot,
512-token prompts, 256 generated tokens per request, thinking and speculation
off, no prompt-cache reuse. Eight requests use one model instance. A warmup
precedes each measurement. Decode throughput counts tokens only during the
shared interval after every request has emitted its first token and before any
request has emitted its final token.

| Configuration | Aggregate decode tokens/s | Output tokens/s including prefill |
|---|---:|---:|
| One request, normal kernels | 50.83 | 34.95 |
| Eight requests, normal kernels | 94.39 | 48.73 |
| Eight requests, force matrix path above one column | 40.51 | 27.93 |

These are single fresh control runs, not three-run medians. The previous
three-repeat eight-request decode measurement was 94.45 tokens/s, consistent
with this control. The forced-path experiment changes only the runtime
`BC250_VK_VECTOR_COLS` setting from 8 to 1. It is a diagnostic experiment, not
a recommended or persistent configuration change.

## GPU operation breakdown

Vulkan timestamp profiling was performed separately from the controls.
Warmup and prefill were excluded using saved log byte offsets and the
feed-forward matrix token dimension. The first and last 20 matching decode
graphs were discarded. The results average 215 one-request graphs and 213
eight-request graphs.

Each graph generates one token per active request: the eight-request column
represents eight output tokens, not one.

| GPU work | One-request step, ms | Eight-request step, ms | Eight-request GPU share |
|---|---:|---:|---:|
| Feed-forward weight matrices | 9.20 | 40.07 | 49.95% |
| Other weight matrices | 4.71 | 22.03 | 27.45% |
| Vocabulary projection | 2.24 | 6.86 | 8.55% |
| Gated DeltaNet and convolution | 0.46 | 2.73 | 3.41% |
| Flash attention | 0.24 | 0.81 | 1.02% |
| Copies, gathers, normalization, and other operations | 2.71 | 7.72 | 9.63% |
| **Total measured GPU execution** | **19.55** | **80.23** | **100%** |

Weight-matrix operations account for approximately 86% of GPU execution.
Attention plus Gated DeltaNet/convolution account for only 4.4%; my earlier
suggestion that the recurrent update might dominate is not supported.

The profiler inserts synchronization and timestamp queries. Its observed
decode rates were 44.77 tokens/s for one request and 90.29 tokens/s for eight,
versus 50.83 and 94.39 without instrumentation. Use the controls for throughput,
and the instrumented timings for attribution. Instrumented eight-request wall
time per decode step is approximately 88.6 ms; measured GPU execution accounts
for about 80.2 ms of that. This points to GPU execution as the principal cost,
not client HTTP handling or server scheduling. This does not measure exact
CPU/GPU overlap or hardware cache/memory-stall counters.

## Why weight reuse does not produce 4× throughput here

A 4× gain over 50.83 tokens/s means approximately 203 tokens/s, requiring an
eight-token step in about 39.3 ms. The feed-forward matrices alone currently
take 40.1 ms. The full eight-token GPU step takes 4.1 times as long as the
single-token GPU step, rather than the approximately two times needed for 4×
throughput.

The backend reports `matrix cores: none` and `int dot: 0` for this BC-250.
Source inspection shows the small-batch Q4_K shader unpacks weights and then
loops over the request columns, performing floating-point multiply-add work
and retaining accumulators for each. It reuses weights, but computation,
activation accesses, and accumulator/register demands still grow with the
batch. The existing kernels do not turn weight reuse into proportional speedup.
Exact attribution among arithmetic, register pressure, and cache/bandwidth
stalls would require additional hardware-counter profiling; these timestamps
alone do not establish that split or a hard hardware ceiling.

The forced matrix-path control falls to 40.51 tokens/s. Simply changing that
dispatch threshold does not recover the expected speedup. Its separate GPU
profile measures 203.06 ms per eight-token graph, including 107.50 ms of
feed-forward matrices, versus 80.23 ms and 40.07 ms with the normal path.

One concrete smaller inefficiency is the recurrent output projection:
`MUL_MAT_VEC q5_K m=4096 n=1 k=4096 batch=8`. Its GPU time grows from 0.90 ms
to 6.53 ms, accounting for 8.14% of the eight-request profile. The model graph
keeps the sequence dimension separate in a 3D tensor before this projection,
then flattens it afterward (`src/models/qwen35.cpp`, around lines 457–465).
Flattening before the projection is an optimization candidate, but was not
implemented or validated in this profiling task. Even eliminating that entire
operation would not close the gap to 4×.

The next optimization targets are the quantized feed-forward kernels, followed
by the recurrent output-projection layout. Increasing concurrency or changing
the context allocation does not address the dominant measured costs.

## Memory and artifacts

Runs never exceed eight slots. A watchdog polls available system RAM every
0.5 seconds, stops the benchmark below 2 GiB available or above 256 MiB of swap
growth, and refuses startup below 10 GiB available RAM. The original Hermes
service is not started. Benchmark servers are terminated after their cases.
Across all six cases, the minimum available RAM was 6.20 GiB, swap growth was
zero, and no watchdog triggered. Final checks confirmed no llama-server
process remained and the original Qwen service was inactive.

- [Control and instrumented results](qwen-kernel-profile-20260928-234049/summary.json)
- [One-request operation breakdown](qwen-kernel-profile-20260928-234049/b1-profile.breakdown.json)
- [Eight-request operation breakdown](qwen-kernel-profile-20260928-234049/b8-profile.breakdown.json)
- [Alternative-path control](qwen-kernel-profile-20260928-234424/b8-matrix-control.json)
- [Alternative-path operation breakdown](qwen-kernel-profile-20260928-234424/b8-matrix-profile.breakdown.json)
- [Profiler runner](../profile_qwen_batching.py)
- [Profile summarizer](../summarize_qwen_profile.py)

Server logs, per-token client timestamps, exact commands, and memory samples
are retained in the corresponding run directories. No model or backend code
was changed.
