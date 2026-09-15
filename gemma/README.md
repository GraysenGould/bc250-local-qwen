# Gemma 4 26B-A4B: Q4 weights, Q8 KV, dynamic expert cache

This experiment extends TurboFieldfare at
`4c6db1e698ea861609109d4bc517410ff302af46`. It preserves the pinned
`mlx-community/gemma-4-26b-a4b-it-4bit` weight values and all top-8 expert
selections. Source revisions are in `source-pins.json`; local changes are in
`patches/q8-kv-and-fixed-expert-cache.patch` and
`patches/dynamic-cache-and-full-context.patch`. The working fixed-cache baseline
was committed and pushed as `ccfea77`.

## Build and install

Requires macOS 26+, Swift 6.2+ (tested with 6.4), Python 3, and Apple Silicon.

```sh
python3 gemma/setup.py --test
```

This downloads pinned source files, checks their Git blob hashes, applies the
patch, builds the CLI and installer, runs focused tests, and installs the text
model into `models/gemma4.gturbo`. Re-running resumes an interrupted model
installation. Use `--skip-model` to build/test without downloading weights.
Source/build output is isolated in `.gemma-runtime/` and excluded from Git.

The Mac-only package manifests omit the app, server, and optional networking
backends. They retain the original tokenizer sources, Jinja, and native
CryptoKit backend. Dependency source licenses remain in their downloaded
directories. No Swift dependencies are added to the Qwen environments.

The installer keeps up to 32 range files in flight, each at most 64 MiB,
while serializing destination writes and verified checkpoint commits.
This stages at most 2 GiB of range data on disk, plus the final model; it does
not retain a complete source checkpoint. Set `GEMMA_DOWNLOAD_WORKERS=8` for
lower download concurrency. On interruption, completed destination ranges
remain resumable; incomplete temporary ranges are downloaded again. Parallel
range retries currently do not populate the upstream retry audit counter.

## Generate

```sh
./run-gemma.sh --chat-prompt "Explain how a hash table handles collisions." --max-new 256
```

The launcher defaults to **Q8 KV, a 262,144-token context limit, and dynamic
expert-cache capacity**. It permits up to 128 experts per layer (the complete
routed expert set), but only allocates what its memory policy allows. It uses
LFU eviction and 128-token chunked prefill.

```sh
# Cap the runtime budget at 10 GiB (includes common weights and workspace):
GEMMA_MEMORY_GIB=10 ./run-gemma.sh --chat-prompt "Your prompt" --max-new 256
# Preserve the previous 6 GiB fixed expert-cache configuration:
GEMMA_DYNAMIC_CACHE=0 ./run-gemma.sh --expert-cache-slots 64 --max-context 32768 \
  --chat-prompt "Your prompt" --max-new 256
# FP16 reference requires fixed-cache mode:
GEMMA_DYNAMIC_CACHE=0 GEMMA_KV_BITS=16 ./run-gemma.sh --expert-cache-slots 64 \
  --max-context 32768 --chat-prompt "Your prompt" --max-new 256
```

`--expert-cache-slots` is the upper bound in dynamic mode. Fixed choices include
8, 16, 24, 32, 48, 64, 72, 80, 85, 96, 112, and 128. Dynamic capacity can use
intermediate integer counts. At least 16 slots per layer remain available for
the prefill pipeline; every routed top-8 expert is still evaluated.

The automatic runtime budget is the smaller of 75% of physical RAM and 95% of
Metal's recommended working set: approximately **11.25 GiB on this Mac**.
`GEMMA_MEMORY_GIB` can lower that budget. The policy reserves the common weights,
512 MiB for other runtime allocations, projected KV storage, and the largest
replacement buffer needed during KV growth. It also checks current process
footprint plus mapped resident pages, and macOS memory-pressure status.
This is a budget policy, not a hard OS memory reservation.

On pressure, the cache shrinks; after 30 quiet seconds and at least eight slots
of estimated headroom, it can add four slots. Resizing occurs only between
completed tokens/prefill chunks, after GPU commands and expert reads finish.
Shrinking retains the hottest LFU/LRU slots without copying weights. Discarded
Metal buffers free their original aligned allocations. New lazy layer opens
use the current capacity, and subsequent prefill plans see the resized budget.

Global KV buffers start at 4K capacity and grow in 4K increments. The prior
quantized history is copied one buffer at a time. The shared attention workspace
grows with it, while local ring geometry stays fixed. A reset permits storage
to return to the initial capacity at the next inference boundary.

The CLI logs `[cache-resize]` and `[KV-grow]` events. `[timing]` reports prefill
seconds/tokens per second, setup seconds, and time to first generated token
(including setup). The existing footer reports decode tokens/s. A token limit
includes both prompt and output; reserve room for the answer.

Run one model process at a time. The implemented capacity reaches the model's
[documented 256K limit](https://ai.google.dev/gemma/docs/core/model_card_4), but
allocation/kernel validation is distinct from processing a real 256K prompt.
See the measured prefill/context limits in the results before estimating latency.

## Q8 implementation

K and V are stored separately in symmetric int8 blocks. Each 64 values has one
FP32 scale: 68 bytes per block, or 8.5 effective bits/value. Quantization occurs
after K normalization/RoPE and V normalization. It never aliases full-attention
K and V, whose values differ despite sharing a raw projection.

One reusable FP16 K/V workspace serves every layer. New rows are quantized into
that layer's persistent cache, then its history is reconstructed into the
workspace for the upstream attention kernels. This baseline saves persistent
memory while retaining the established attention implementation. It adds
conversion work; it is not a fused Q8 attention kernel.

The 25 sliding layers retain bounded rings. The five global layers retain all
history up to the configured context. Runtime allocation includes 280 rows of
prefill/image slack, so its local ring capacity is 1,304 rows. This exceeds the
1,152-row assumption in the initial research note.

| Configured context | Persistent Q8 | Shared FP16 workspace | FP16 reference cache |
| ---: | ---: | ---: | ---: |
| 4K | 177.8 MiB | 16 MiB | 334.7 MiB |
| 8K | 220.3 MiB | 32 MiB | 414.7 MiB |
| 32K | 475.3 MiB | 128 MiB | 894.7 MiB |
| 64K | 815.3 MiB | 256 MiB | 1,534.7 MiB |
| 128K | 1,495.3 MiB | 512 MiB | 2,814.7 MiB |
| 256K | 2,855.3 MiB | 1,024 MiB | 5,374.7 MiB |

These are capacities once that history has grown (or immediately in fixed
mode), separate from common weights, expert
slots, other workspace, allocator overhead, and macOS file cache. The runtime
prints actual KV byte allocations when initialized.

## Validation

The fixed-cache baseline passed 33 tests. The dynamic version passes **39**
focused tests across cache resizing, Q8, KV management, and expert streaming.
New coverage includes released buffer lifetimes, hot-expert preservation,
shrink/regrow cycles, budget pressure and recovery, growing global history,
reset, and actual allocation plus GPU attention over all 262,144 KV positions. The new tests check zero/small-value round trips, quantization error,
separate K/V, cross-layer history preservation with shared scratch, ring
wraparound, memory accounting, chunked writes across a ring boundary, 85-slot expert
replacement, and attention outputs against an independent
FP16 reference at both Gemma head sizes (relative error below 2% on test inputs).
This does not establish a model-level quality-loss bound.

```sh
# Also handles the Swift 6.4 CLT macro-plugin workaround:
python3 gemma/setup.py --skip-model --test
```

The fixed-cache baseline generated a complete 513-token answer with identical text
at both cache sizes. Measured decode rates were **28.301 tokens/s** with 64
slots and **30.176 tokens/s** with 85 slots, after separate warmup runs. Peak
sampled process footprints were 6.855 and 8.805 GiB respectively. These fixed-cache results predate the dynamic default. Measurements used AC power and 32K
configured context with a 61-token prompt; this is not a full-context result.

See [raw results and benchmark details](../results/gemma/README.md). Reproduce
one measured case (choose a new label for every run):

```sh
python3 gemma/benchmark.py --label my-q8-run --slots 64 --bits 8 --context 32768
```

A longer validation run processed 3,015 prompt tokens, crossed the sliding-ring
boundary, and completed a coherent 563-token answer at 22.338 decode tokens/s.
This does not validate a full 32K history or quantify quality loss against FP16.

## Prefill and thermal measurements

`gemma/benchmark.py --dynamic --slots 128 --context 262144 --label unique-name`
records dynamic mode explicitly. Without `--dynamic`, the helper preserves the
fixed-cache comparison mode. Use `--prompt-file messages.json` for a custom
prompt and `--timeout SECONDS` for a bounded run. Interrupted prompts retain
prefill-progress logs and are not reported as completed measurements.

`gemma/create_prefill_prompts.py` builds a reproducible technical-source corpus;
it requires Python `tokenizers` (tested with 0.23.2). The saved prompts and
SHA-256 manifest are in `results/gemma/prefill-prompts`. The largest prompt
cycles the full archive twice; smaller prompts use one distinct prefix.

```sh
# Saved benchmark prompts are already included. Optional helper environment:
python3.12 -m venv .venv-gemma-tools
.venv-gemma-tools/bin/python -m pip install -r gemma/requirements-tools.txt
# For a new source snapshot, choose a fresh directory:
.venv-gemma-tools/bin/python gemma/create_prefill_prompts.py --output results/gemma/new-prompts
python3 gemma/thermal_test.py --minutes 2 --label my-thermal-test
```

The thermal helper requires `macmon`. It runs the prefill ladder for the chosen
load duration, then a short fixed-prompt final probe and 60 seconds of cooldown.
Sensors include average CPU/GPU temperatures, GPU clock/power, and RAM/swap.
The initial/final probes help separate thermal effects from context-length effects,
but are not a controlled thermal-throttling experiment.

### Measured prefill and warm-machine behavior

The completed probes processed 4,069 tokens at **60.98 input tokens/s** and
16,358 tokens at **49.06 input tokens/s**. Time to first token was 68.19 and
335.23 seconds respectively. The same short decode probe fell from 31.23 to
24.93 tokens/s after warming, with identical output and 99 expert slots in both
runs. The actual prefill runs resized between 79 and 99 slots (7.41–9.29 GiB).
See [thermal/prefill results](../results/gemma/dynamic-thermal-v2/README.md).

A 262,144-token prompt would take about **89 minutes if the measured 16K rate
stayed constant**. Five global-attention layers do increasing work as the input
grows; shrinking the expert cache can add SSD reads, and the baseline Q8 path
also restores history into an FP16 workspace. A full-context run may therefore
take longer. The user declined that long validation: **32,741 input tokens is
the largest completed real prompt in this task**. The 256K result establishes
storage/addressing and attention-kernel behavior, not full-model quality or latency.

The subsequently requested 32K probe completed **32,741 input tokens** in
**681.607 seconds (48.035 input tokens/s)**, with time to first token of
683.155 seconds. Its 128-token continuation measured 7.653 decode tokens/s.
See the [consolidated results and charts](../results/gemma/RESULTS.md) and
[32K report](../results/gemma/dynamic-prefill-32k/README.md). This run started
cooler than the earlier 16K probe, so the comparison is not thermally controlled.
