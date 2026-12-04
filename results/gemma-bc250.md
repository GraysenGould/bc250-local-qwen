# Gemma 4 26B-A4B: BC-250 light validation

## Resident-expert update

The original 64K deployment kept four MoE layers on the CPU because it appeared
to leave more memory margin. That was the primary performance mistake: the
generic Vulkan path had to pull those experts into the device's compute path for
every generated token. The BC-250 is a unified-memory APU, but that placement
still loses the resident GPU buffer path and adds synchronization/copy overhead.

The live server now uses all Vulkan-resident weights, a 65,536-token Q4 KV cache,
two sliding-window checkpoints, and one slot. This retains Hermes's required 64K
window while fitting the full model in the unified-memory budget.

| Configuration | Context | CPU expert layers | Mac prompt decode | Code decode |
|---|---:|---:|---:|---:|
| Original live deployment | 65,536 | 4 | 33.06 tok/s | 34.17 tok/s |
| Full-GPU placement test | 16,384 | 0 | 57.71 tok/s | — |
| Full-GPU placement test | 32,768 | 0 | 57.48 tok/s | — |
| Full-GPU placement test | 65,536, Q4 KV | 0 | 57.12 tok/s | — |

The 64K Q4-KV result is **73% faster** than the original Mac-prompt deployment
and 1.73× as fast. The final Hermes smoke passed with this configuration in
28.62 seconds. Memory remains tight: the final snapshot had about 0.70 GiB
available and 0.54 GiB zram swap used system-wide.

The nominal memory-bandwidth ratio does not translate directly to model speed.
This kernel mix uses quantized dequantization, attention, routing and Vulkan
dispatches; the earlier CPU-expert transfers obscured the device's bandwidth.
The Linux backend does not implement the Mac runtime's SSD/LFU expert cache. An
experimental Vulkan expert-pool branch was compiled and tested: its 64K Q8 mode
reserved no pool under its conservative KV estimate and decoded at 12.94 tok/s;
the 64K Q4 mode exceeded the unified-memory budget during startup. It is not used.

Completed 2026-09-15. Gemma replaces Qwen as the live Hermes model at
`http://127.0.0.1:8092/v1`, alias `gemma-4-26b-a4b`. The model referred to as
"36B" in the request is **26B-A4B** in the repository's Mac experiments.

## Original 64K Q8 CPU-expert probes

| Probe | Input tokens | Output tokens | Prefill tokens/s | Decode tokens/s | Wall time |
|---|---:|---:|---:|---:|---:|
| Arithmetic | 30 | 4 | 33.76 | 28.50 | 1.02 s |
| Saved Mac coastal-wetlands prompt | 61 | 512 | 63.72 | **33.06** | 16.44 s |
| Python interval merging | 69 | 213 | 97.74 | **34.17** | 6.93 s |

All three had zero reused prompt tokens. The server and weights were warm;
these wall times exclude model loading. Arithmetic returned `323`. The generated
Python passed its three assertions plus four independent checks for unsorted
input, non-mutation, negative endpoints and nested intervals.

The Mac probe reused the exact saved prompt, temperature 0.2, top-k 64, top-p
0.95, seed 20260721 and 512-token limit. Its output reached that limit. The other
probes were greedy. Raw requests, responses and timings:
[`gemma-bc250-light-final.json`](gemma-bc250-light-final.json).
Code verification: [`gemma-bc250-code-check.json`](gemma-bc250-code-check.json).

The saved Mac run reported **31.23 tokens/s initially** and **24.93 tokens/s
after its workload** on this prompt. BC-250's final short result is slightly
above the former. This is not a controlled hardware comparison: the Mac uses
MLX-converted Q4 weights and a custom Swift/Metal SSD expert cache; BC-250 uses
Unsloth UD-IQ4_XS and llama.cpp/Vulkan. Outputs and thermal histories differ.
Mac evidence: [`gemma/dynamic-thermal-v2/summary.json`](gemma/dynamic-thermal-v2/summary.json).
No thermal measurements were taken for this migration.

## Placement and cache adjustments

- Eight CPU expert layers: **19.20 tokens/s** on the Mac prompt; 498 output
  tokens ended naturally. Four CPU expert layers: **30.77 tokens/s**, 512 tokens.
  These were single short tuning probes, not a statistically controlled sweep.
- Capped sliding-window checkpoints at two.
  The upstream default of 32 allowed about 106 MiB per observed checkpoint to
  accumulate and increase memory pressure. The first Hermes smoke took 59.14 s;
  after the cap, its repeat took **42.03 s**. The last response's decode rate
  improved from 7.15 to 33.75 tokens/s. Other warm-state differences may contribute.
- All experts remain available. No expert pruning, speculative draft, or lossy
  speculative acceptance is used. The previous Qwen/DFlash service is disabled.

Final settings: 65,536 context tokens, one slot, Q4 K/V, batch 256, microbatch
128, six CPU threads, flash attention, zero CPU expert layers, two checkpoints.
Extra RAM/idle-slot prompt caching and context shifting are disabled. Final
idle snapshot: about **1.50 GiB available memory**, with **0.66 GiB zram swap
used**, machine-wide. This is limited headroom, not a full-context memory test.

## Hermes and scope

- Main and compression model aliases point to Gemma, both with explicit 64K
  context. Compression trigger is 32K; response cap is 8K.
- A real isolated Hermes session read a file, executed it with the terminal
  tool, reported the correct success marker and stopped. Approximately 4K input
  tokens; three model calls. No personal memory or messaging data were used.
- Dedicated Chromium navigation returned `https://example.com/` and title
  `Example Domain`. Restart exposed a stale lock from an old hostname; it was
  removed after confirming the recorded process and profile browser were gone.
- Gemma, gateway and browser services are active and enabled. Qwen is inactive
  and disabled. Qwen weights and historical benchmark results are retained.

No full-context benchmark, long-context quality evaluation, HumanEval run, or
new lossy/lossless comparison was performed. A loaded 64K cache is not evidence
of long-context quality or speed. These short checks do not establish the prior
Qwen experiment's 10% score-loss bound for this different model/quantization.
Compression configuration was checked; a large summarization workload was not run.

Evidence: [deployment](hermes-gemma-bc250-setup.json),
[Hermes tool transcript](hermes-gemma-bc250-agent.json),
[browser](hermes-gemma-bc250-browser.json),
[final server log](gemma-bc250-final-server.txt),
[model checksum](gemma-bc250-model-verification.txt).
