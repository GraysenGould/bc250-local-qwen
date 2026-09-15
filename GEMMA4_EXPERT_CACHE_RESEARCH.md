# Gemma 4 26B-A4B on this 16 GiB M5 Air

Research date: 2026-09-15. Research and source inspection only; no Gemma weights downloaded, inference run, applications closed, or system memory settings changed.

## Recommendation

Use **TurboFieldfare as the first runtime to validate**, then extend its existing expert cache if the baseline works. It supplies most of the difficult machinery already. Start with text-only Q4 weights, FP16 KV, one request, 8K context, 16 expert slots per layer, and chunked prefill. Measure 32 slots next. An eventual **6–8 GiB expert cache with pressure-aware shrinking** is plausible, but is not an existing supported configuration.

Keep FP16 KV initially: bounded local attention makes its memory cost modest, and it avoids introducing another numerical change while validating expert movement. Q8 KV can follow with separate quality checks.

## Starting conversation: what carries forward

I recovered the [shared conversation](https://chatgpt.com/share/6aa9a558-4b4c-83ea-9dc4-5e2fb88189de) and followed its final, corrected proposal:

- Cache complete `(layer, expert)` blocks dynamically; keep common text weights resident.
- Preserve every router-selected expert and its weight. No pruning or static cold-expert assignment.
- Bound local-attention KV, retain all global-attention context, and use chunked prefill.
- Measure memory pressure and actual storage traffic, not cache hit rate alone.
- Treat its 8 GiB / Q8 KV / 32K configuration as a design estimate.

Its earlier mixed GB/GiB and Q4_K_M accounting should not be reused. Its contribution-based pruning findings do not establish access-frequency coverage. The research below focuses on the two most relevant inherited sources, ELDR and MawForge, and an additional runnable implementation.

## This machine

Read-only inspection found:

| Item | Observed |
| --- | --- |
| Hardware | MacBook Air, Apple M5, 10 CPU cores, 8 GPU cores |
| Physical unified memory | 17,179,869,184 bytes = 16 GiB |
| macOS / Swift | 26.6.2 / 6.4 |
| Available disk at inspection | Approximately 371 GiB |
| Metal recommended working set | 12,713,115,648 bytes = approximately 11.84 GiB |
| Existing environment | MLX 0.32.2, mlx-vlm 0.7.0 |

The Metal recommendation is neither additional RAM nor an exclusive entitlement for our process. The existing mlx-vlm Gemma implementation has sparse expert computation and rotating local KV, but its `SwitchGLU` path does not itself provide the bounded SSD expert cache requested here.

The initial VM sample showed about 3.9 GiB of free pages, 1.84 GiB wired, and 0.37 GiB compressor storage, with zero swap-ins/outs reported. These are different accounting categories from Activity Monitor's App Memory. Do not equate the user's approximately 4 GB of app memory with the complete OS/background budget.

For initial planning, retain a provisional 4 GiB OS/background allowance and revise it from physical footprint and pressure measurements. If background use exceeds that allowance by 1 GiB, reduce the expert budget by 1 GiB. Explicit expert eviction should make room before inference provokes application swapping. Closing expendable applications can help later, but should not be assumed in the baseline budget.

## Existing work worth reusing

### TurboFieldfare — preferred implementation starting point

Source inspected at commit `4c6db1e698ea861609109d4bc517410ff302af46`.

Its documented design includes text-only range-based installation, quantized expert blocks, shared-memory Metal buffers, per-layer LFU eviction with recency tie-breaking, LRU as an alternative, and chunked prefill. It stores local KV in rings and full-attention KV separately. The installer copies quantized values without requantization. [System design](https://github.com/drumih/turbo-fieldfare/blob/4c6db1e698ea861609109d4bc517410ff302af46/docs/SYSTEM_DESIGN.md)

The public runtime accepts **8, 16, 24, or 32 slots per layer**. Chunked prefill requires at least 16. Slot count is a load-time setting; changing it in the app requires reload. [Runtime configuration source](https://github.com/drumih/turbo-fieldfare/blob/4c6db1e698ea861609109d4bc517410ff302af46/Sources/TurboFieldfare/Runtime/Configuration/RuntimeConfiguration.swift), [runtime controls](https://github.com/drumih/turbo-fieldfare/blob/4c6db1e698ea861609109d4bc517410ff302af46/docs/RUNTIME_CONTROLS.md)

Inspection confirms that each expert slot owns a page-rounded allocation wrapped with `makeBuffer(bytesNoCopy:)`. Misses use parallel `pread` calls. Slot arrays and slot count are immutable after construction: dynamic membership exists, but live capacity reduction does not. The planner reserves selected slots and can exclude slots still in use. [Expert streamer source](https://github.com/drumih/turbo-fieldfare/blob/4c6db1e698ea861609109d4bc517410ff302af46/Sources/TurboFieldfare/Infrastructure/Streaming/PreadExpertStreamer.swift)

The decode runner already contains overlap between shared-expert GPU work and routed-expert reads, plus a cached-expert early-work path. This makes it a useful foundation for the later latency work; it does not establish that misses are fully hidden on this M5. [Decode source](https://github.com/drumih/turbo-fieldfare/blob/4c6db1e698ea861609109d4bc517410ff302af46/Sources/TurboFieldfare/Runtime/Inference/RealForwardRunner.swift)

Its earlier K4/V4 KV experiment failed quality checks and also lost its memory advantage because its allocation grew across all layers. That is a failure of that implementation, not evidence against all KV quantization. [Optimization report](https://github.com/drumih/turbo-fieldfare/blob/4c6db1e698ea861609109d4bc517410ff302af46/docs/OPTIMIZATION_JOURNEY.md)

### MawForge — useful evidence, not a verified installation path

The inherited paper reports Gemma Q8 on a 24 GB M5 Pro. At 35% expert residency, it reports 86.73% cache hits and 13.86 tokens/s; at 65%, hits improve to 95.03% while speed falls to 1.30 tokens/s. This supports testing memory pressure alongside reuse, but is not a speed forecast for this Mac. Its runs use four prompt classes and short 96-token completions. Notably, its reported 32K KV allocation is **6.875 GiB**, far above the bounded layout below. The paper references local evidence paths; I did not locate a usable public code repository in this search. [MawForge paper](https://arxiv.org/html/2607.09686v1)

### ELDR — evidence for locality

ELDR finds workload-dependent expert use and strong prefill/decode activation correlation for Gemma. This supports logging prompt routing and evaluating reuse across generation. It does not give the cache-hit curve for our prompts, cache policy, Q4 checkpoint, or machine. [ELDR, sections 3.2–3.3](https://arxiv.org/html/2607.00466v1)

### flash-moe-gemma — secondary source

Inspected commit `7c4724527f8bda8e23a5db8de10e08c25bf1f34b`. It includes Metal-buffer LRU caches, malloc-backed shared-buffer caches, and parallel expert reads. This is another concrete source of reusable code, but TurboFieldfare more directly documents the bounded KV and installation path needed here. Neither was benchmarked in this research pass. [Repository](https://github.com/jrodriguez1406consulting/flash-moe-gemma)

## Weight and KV accounting

Use the pinned MLX checkpoint `mlx-community/gemma-4-26b-a4b-it-4bit`, revision `0d77464eeb233a2da68ebf9d7dc4edaac7db956d`. It uses group-64 affine Q4 with Q8 routers. The architecture has 30 layers, 128 routed experts per layer, and top-8 routing. [Checkpoint configuration](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-4bit/blob/0d77464eeb233a2da68ebf9d7dc4edaac7db956d/config.json)

The following storage sizes are documented for TurboFieldfare's repack, not measured from a local installation:

| Component | Bytes | GiB |
| --- | ---: | ---: |
| Common text weights | 1,353,771,068 | 1.261 |
| All routed expert blocks | 12,897,484,800 | 12.012 |
| One expert block | 3,358,720 | 3.203 MiB |
| 16 slots × 30 layers | 1,612,185,600 | 1.501 |
| 32 slots × 30 layers | 3,224,371,200 | 3.003 |
| 64 slots × 30 layers, proposed extension | 6,448,742,400 | 6.006 |
| 80 slots × 30 layers, proposed extension | 8,060,928,000 | 7.507 |
| 85 slots × 30 layers, proposed extension | 8,564,736,000 | 7.977 |

[Repack resource sizes](https://github.com/drumih/turbo-fieldfare/blob/4c6db1e698ea861609109d4bc517410ff302af46/docs/SYSTEM_DESIGN.md)

For the 128-token prefill setting, calculate FP16 KV as:

```text
local:  25 layers × 1152 rows × 8 KV heads × 256 dimensions × K+V × 2 bytes
global:  5 layers × context  × 2 KV heads × 512 dimensions × K+V × 2 bytes
total:  225 MiB + context × 20 KiB
```

K and V share a raw projection in full-attention layers, but receive different normalization/rotation. They need separate stored values. The implementation allocates buffers for the configured context at initialization; written contents grow during generation. A genuinely incremental allocation scheme is a separate extension. [KV allocation source](https://github.com/drumih/turbo-fieldfare/blob/4c6db1e698ea861609109d4bc517410ff302af46/Sources/TurboFieldfare/Runtime/KVCache/KVCacheManager.swift)

These are calculated capacities, excluding allocator overhead and runtime workspace:

| Total tokens | FP16 KV GiB | Theoretical expert allowance GiB* |
| ---: | ---: | ---: |
| 8,192 | 0.376 | 8.61 |
| 16,384 | 0.532 | 8.46 |
| 32,768 | 0.845 | 8.14 |
| 65,536 | 1.470 | 7.52 |
| 131,072 | 2.720 | 6.27 |
| 262,144 | 5.220 | 3.77 |

\*16 GiB minus 4 GiB OS/background, 1.261 GiB common weights, 1 GiB runtime/workspace, 0.75 GiB headroom, and KV. This is a feasibility envelope, not an instruction to fill every available byte. The 128K/256K rows are arithmetic extrapolations, not validated runtime configurations. OS file caching may duplicate expert data and must be measured separately.

Thus **32K looks like a sensible target and 64K looks memory-plausible even with FP16 KV**. Actual long-prompt latency and memory peaks remain unknown. Begin at 8K and earn the larger context through measurements.

## Interpreting “one SSD expert per token”

Top-8 routing happens at each of 30 layers: **240 routed selections per generated token**. One miss among eight at each layer means 30 misses/token, approximately **96.1 MiB of application reads per token**, and an 87.5% selection hit rate. One miss over the entire model would instead require approximately 99.58% hits.

At an illustrative 3 GiB/s effective read bandwidth, 96.1 MiB takes about 31 ms of transfer time before other overhead. This is arithmetic, not an SSD measurement. OS-cache hits may avoid physical SSD reads entirely. Measure both the number of misses per layer/token and physical disk traffic; an average miss count hides bursts.

The first milestone should preserve correct execution for any selected set, including eight misses. Complete latency hiding can wait.

## Concrete implementation and validation sequence

1. **Existing-runtime baseline:** install the pinned text pack using its bounded repacker; validate 8K, FP16, 16-slot LFU, then 32 slots. Use short fixed prompts and record output, prompt time, decode speed, cache misses, physical footprint, compression/swap deltas, and storage traffic. Report cold/warm conditions honestly; initial integrity hashing can warm the OS cache.
2. **Larger cache:** after baseline correctness, extend allowed capacity and audit assumptions in prefill and decode. Test approximately 6 GiB before 7–8 GiB. Compare LFU and LRU on identical prompts; add segmented LRU only if traces support it.
3. **Actual shrinking:** add a byte budget based on KV capacity, workspace peaks, background pressure, and headroom. Release evicted slot allocations after GPU/I/O completion. Invalidating cache entries while retaining their buffers does not reclaim the memory needed by KV. Avoid allocating a complete replacement cache beside the old one.
4. **KV growth:** initially reserve KV for a known context. For gradual exchange of expert memory for KV, introduce chunked global KV growth or a validated virtual-reservation strategy. Shrink before each growth step; preserve local rings and all global history. Use hysteresis to avoid repeated shrink/grow churn.
5. **Validate the exchange:** ensure forced misses/reloads preserve reference logits within the runtime's numerical tolerance, in-flight slots cannot be evicted, physical memory actually falls on shrinking, local KV remains bounded after wraparound, and generated history survives global KV growth. Exercise real 8K/32K/64K prompts rather than merely selecting those limits.
6. **Later:** Q8 KV with quality evaluation; prompt-informed cache policies; read/compute overlap tuning. No speculative decoder is needed for the basic milestone.

The useful next action is an existing-runtime baseline. The research establishes a concrete reuse path and the missing extension boundaries; it does not yet establish a working or fast Gemma deployment on this Mac.
