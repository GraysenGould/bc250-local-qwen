# Qwen3.5-9B Q8_0 batching — 2026-09-29

Q8_0 completed three measured runs at each of 1, 2, 4, and 8 concurrent
requests. All configurations fit with the 4,096-token per-request context
allocation. The minimum observed available system RAM at eight requests was
2.63 GiB. No memory watchdog or cgroup limit stopped a run.

Q8 did not improve throughput over Q4_K_M on this BC-250/Vulkan configuration.
At eight requests it produced 62.01 aggregate decode tokens/s, versus 94.34
for a fresh Q4 control after the Q8 sweep: 34.3% lower throughput, or about
52% more elapsed decode time per output token at the same concurrency.

## Results

Q8 values are medians of three repeats. RAM is the minimum across model load,
warmup, and measured requests at that batch size.

| Concurrent requests | Prefill input tokens/s | Decode output tokens/s | End-to-end input + output tokens/s | End-to-end output tokens/s | Whole-batch time, seconds | Minimum available RAM, GiB |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 225.90 | 35.20 | 80.72 | 26.91 | 9.51 | 4.58 |
| 2 | 220.92 | 51.56 | 106.90 | 35.63 | 14.37 | 4.42 |
| 4 | 216.73 | 54.00 | 107.65 | 35.88 | 28.54 | 3.67 |
| 8 | 215.72 | 62.01 | 114.91 | 38.30 | 53.47 | 2.63 |

Going from one to eight Q8 requests increased decode throughput 1.76× and
combined input-plus-output throughput 1.42×.

The fresh, uninstrumented Q4 eight-request control reached 94.34 decode
tokens/s and 146.98 combined tokens/s. It was one control run, not a median
of three. It agrees with the earlier three-repeat Q4 decode median of 94.45
tokens/s. Relative to the fresh control, Q8 combined throughput was 21.8%
lower. The earlier Q4 single-request control was 50.83 decode tokens/s;
Q8's 35.20 tokens/s is 30.8% lower.

## Method

- AMD BC-250, existing llama.cpp Vulkan build, full GPU offload.
- Same pinned source revision and tensor names/dimensions as the Q4 model.
- One model instance with 1, 2, 4, or 8 request slots.
- 4,096-token context cap per slot; total context allocation grows with slots.
- 512 input tokens and 256 generated tokens per request; this is not a test
  of full-4K input prompts.
- Greedy, thinking off, no speculative decoding, ignore EOS to obtain fixed
  output lengths, no prompt-cache reuse, 32-output-token warmup.
- Prefill is measured separately using 512-input/1-output-token requests:
  aggregate input tokens divided by batch wall time, including first-token
  delivery and request overhead.
- Decode uses streamed token timestamps only during the interval after all
  requests have emitted their first token and before any has emitted its last.
- Combined throughput is `(batch × (512 + 256)) / full-batch wall time`.
- `-b 512 -ub 256 -t 6 -fa on --fit off`, F16 KV defaults,
  `BC250_VK_VECTOR_COLS=8`, matching the prior Q4 configuration.

The simple model smoke completion correctly began with `Paris` for
`The capital of France is`. This is a throughput experiment, not a comparative
answer-quality evaluation.

## Memory safeguards and observed behavior

The runner requires 12 GiB available before loading Q8 and estimates headroom
before increasing concurrency. It samples system-wide available RAM every
0.25 seconds and kills only its benchmark scope below 2 GiB available or above
128 MiB of new system swap usage during a case. Each transient scope also has
`MemoryMax=12G` and `MemorySwapMax=0`. GPU-driver allocations are not fully
represented by the scope's memory accounting, so the system-wide watchdog is
necessary in addition to the cgroup limit.

Initial Q8 loading increased system swap usage by approximately 118 MiB;
the two-request case added at most 3.2 MiB. The four- and eight-request cases
had no positive swap growth. At the sampled four-request point the benchmark
scope's own swap usage was zero. No cutoff fired, and there was no memory
exhaustion or freeze during these tests.

All benchmark servers were terminated afterward. The original
`qwen-bc250-hermes.service` remains inactive; its enable-on-boot setting was not
changed. The verified Q8 model remains on disk. The redundant 644 MiB incomplete
download from the initial transfer was removed after verification.

## Model and reproduction

Source: [Unsloth Qwen3.5-9B Q8_0 at the pinned revision](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q8_0.gguf).

- File: `models/Qwen3.5-9B-Q8_0.gguf`
- Size: 9,527,502,048 bytes (8.87 GiB)
- Revision: `3885219b6810b007914f3a7950a8d1b469d598a5`
- Verified SHA-256: `809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4`
- 427 tensors; names and dimensions match Q4; 250 Q8_0 tensors and 177 F32 tensors.
- 8,953,803,264 parameters; no MTP tensors.

To repeat the sweep with the already downloaded model and no other server running:

```sh
python3 benchmark_qwen_q8.py
```

- [Q8 summary](qwen-q8-batching-20260929-002117/summary.json)
- [Q8 raw runs](qwen-q8-batching-20260929-002117/runs.jsonl)
- [Fresh Q4 control](qwen-kernel-profile-20260929-003139/b8-control.json)
- [Model provenance](qwen-q8-provenance.json)
- [Benchmark runner](../benchmark_qwen_q8.py)
- [Pinned, checksum-verified downloader](../download_qwen_q8.py)

Exact commands, memory samples, server logs, and smoke results are retained in
the Q8 run directory. Production serving configuration was not changed.
