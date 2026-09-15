# Gemma 4 26B-A4B: Q4 weights, Q8 KV, fixed expert cache

This experiment extends TurboFieldfare at
`4c6db1e698ea861609109d4bc517410ff302af46`. It preserves the pinned
`mlx-community/gemma-4-26b-a4b-it-4bit` weight values and all top-8 expert
selections. Source revisions are in `source-pins.json`; local changes are in
`patches/q8-kv-and-fixed-expert-cache.patch`.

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

The launcher defaults to Q8 KV, 32K context, 64 expert slots per layer
(6.006 GiB), LFU eviction, and 128-token chunked prefill. This is a fixed
capacity cache with changing expert membership. Larger fixed configurations
are available through `--expert-cache-slots`: 72 (6.757 GiB), 80 (7.507 GiB),
85 (7.977 GiB). Memory-driven resizing is not implemented.

Use `GEMMA_KV_BITS=16 ./run-gemma.sh ...` for the FP16 reference path.
Run one model process at a time. The footer reports prompt and generated token
counts, decode tokens/s, decode duration, and the stop reason.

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

These are allocated buffer capacities, separate from common weights, expert
slots, other workspace, allocator overhead, and macOS file cache. The runtime
prints actual KV byte allocations when initialized.

## Validation

The first focused test run passed 33 tests across Q8, KV management, and expert
streaming. The new tests check zero/small-value round trips, quantization error,
separate K/V, cross-layer history preservation with shared scratch, ring
wraparound, memory accounting, chunked writes across a ring boundary, 85-slot expert
replacement, and attention outputs against an independent
FP16 reference at both Gemma head sizes (relative error below 2% on test inputs).
This does not establish a model-level quality-loss bound.

```sh
cd .gemma-runtime
bash Scripts/test.sh -c release --filter 'Q8KVCacheTests|KVCacheManagerTests|PreadExpertStreamerTests'
```

The installed model generated a complete 513-token answer with identical text
at both cache sizes. Measured decode rates were **28.301 tokens/s** with 64
slots and **30.176 tokens/s** with 85 slots, after separate warmup runs. Peak
sampled process footprints were 6.855 and 8.805 GiB respectively. The default
remains 64 slots for memory headroom. Measurements used AC power and 32K
configured context with a 61-token prompt; this is not a full-context result.

See [raw results and benchmark details](../results/gemma/README.md). Reproduce
one measured case (choose a new label for every run):

```sh
python3 gemma/benchmark.py --label my-q8-run --slots 64 --bits 8 --context 32768
```

A longer validation run processed 3,015 prompt tokens, crossed the sliding-ring
boundary, and completed a coherent 563-token answer at 22.338 decode tokens/s.
This does not validate a full 32K history or quantify quality loss against FP16.
