# Gemma Q8 KV fixed-cache baseline

See [all Gemma results and charts](RESULTS.md) for the consolidated reference,
including dynamic caching, prefill, thermals, and 256K memory accounting.

## Setup

Apple M5 MacBook Air, 10 CPU cores, 8 GPU cores, 16 GiB RAM; macOS 26.6.2; Swift 6.4. Low Power Mode off. All generation runs below used AC power. See [system metadata](system.json).

Runtime: TurboFieldfare `4c6db1e698ea861609109d4bc517410ff302af46` plus the [local patch](../../gemma/patches/q8-kv-and-fixed-expert-cache.patch). Model: `mlx-community/gemma-4-26b-a4b-it-4bit`, revision `0d77464eeb233a2da68ebf9d7dc4edaac7db956d`. The installer verified every output before finalizing. The manifest SHA-256 is recorded in system metadata.

## Complete short-answer comparison

Each configuration received one discarded warmup followed by one measured run in a fresh process. Both measured runs generated identical text and stopped normally.

| Expert slots/layer | Expert capacity | Decode tokens/s | Prompt / generated tokens | Decode time | Total wall time | Peak sampled footprint |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 6.006 GiB | **28.301** | 61 / 513 | 18.13 s | 25.92 s | 6.855 GiB |
| 85 | 7.977 GiB | **30.176** | 61 / 513 | 17.00 s | 24.38 s | 8.805 GiB |

The 85-slot run was 6.6% faster and used about 1.95 GiB more process memory. The launcher keeps 64 slots as its default. Both measured runs had zero system swap-out delta; background swap already existed. Native `proc_pid_rusage` physical footprint is sampled every 0.5 seconds, rather than summing RSS shared pages.

All cases use Q8 KV, 32,768 configured context, LFU expert eviction, prefill on with 128-token chunks, RDADVISE off, temperature 0.2, top-k 64, top-p 0.95, and seed 20260721. Q8 persistent capacity is 475.3 MiB plus 128 MiB shared FP16 workspace. Dynamic cache capacity and fused Q8 attention are not implemented.

## Reproduce and inspect

### measured-q8-slots64

```sh
GEMMA_KV_BITS=8 ./run-gemma.sh --messages-file gemma/prompts/short-explanation.json --max-context 32768 --expert-cache-slots 64 --max-new 1024 --temperature 0.2 --top-k 64 --top-p 0.95 --seed 20260721
```

Exit code: 0.

```text
[stop=endOfTurn prefill=61tok new=513tok decode=18.13s tok/s=28.301]
```

[Output](measured-q8-slots64/stdout.txt) · [stderr](measured-q8-slots64/stderr.txt) · [settings and results](measured-q8-slots64/result.json) · [memory samples](measured-q8-slots64/samples.json)

### measured-q8-slots85

```sh
GEMMA_KV_BITS=8 ./run-gemma.sh --messages-file gemma/prompts/short-explanation.json --max-context 32768 --expert-cache-slots 85 --max-new 1024 --temperature 0.2 --top-k 64 --top-p 0.95 --seed 20260721
```

Exit code: 0.

```text
[stop=endOfTurn prefill=61tok new=513tok decode=17.00s tok/s=30.176]
```

[Output](measured-q8-slots85/stdout.txt) · [stderr](measured-q8-slots85/stderr.txt) · [settings and results](measured-q8-slots85/result.json) · [memory samples](measured-q8-slots85/samples.json)

## Interpretation and protocol deviations

- These are local measurements, not a performance ceiling or a general workload average. Only the short case has a warmup/measured cache comparison; the full upstream three-case community suite was not run.
- The upstream frozen short-explanation prompt and sampling settings are preserved. Changes from its standard protocol are Q8 KV, larger fixed expert caches, 32K configured context rather than 4K, and the modified local CLI build.
- A 32K capacity setting does not mean the KV history was filled to 32K. Decode timing excludes startup and prompt processing. Total wall time includes them.
- The initial 64-token smoke result (23.272 tokens/s, 8K capacity) ended at the requested token limit and is not used as the complete-answer speed result.
- The Q8 kernels passed focused numerical and cache-behavior tests, but coherent text and identical output across cache sizes do not establish a quality-loss bound against FP16.
- This run does not measure cache hit rates or validate the hypothesis of only one SSD expert miss per layer. Filesystem caching and expert caching both affect reads.
- Ollama was idle with no model loaded. Its quit request returned “User canceled”; it was left running. Other desktop/session processes remained active. See the [memory review](memory-review.json).

## Validation artifacts

- [33 passing focused tests](q8-tests.txt).
- [Verified model installation log](install.txt).
- Warmup runs: [64 slots](warmup-q8-slots64/result.json), [85 slots](warmup-q8-slots85/result.json).

## Longer-prompt validation

A separate run processed 3,015 prompt tokens and generated 563 tokens to a normal
end of turn, crossing the sliding-ring boundary. It measured **22.338 decode
tokens/s** with 64 expert slots and Q8 KV. This was a single validation run with
no separate long-case warmup and is not included in the short-answer comparison.
The answer was coherent and did not loop. It summarizes the frozen upstream
project document (including its original FP16/16-slot settings), rather than
reporting the settings of this local modified runtime.

Peak sampled footprint: 6.864 GiB; total wall time: 81.24 seconds. Exit code: 0.

```text
[stop=endOfTurn prefill=3015tok new=563tok decode=25.20s tok/s=22.338]
```

[Output](validation-q8-long-slots64/stdout.txt) · [full command, settings and results](validation-q8-long-slots64/result.json) · [memory samples](validation-q8-long-slots64/samples.json)
