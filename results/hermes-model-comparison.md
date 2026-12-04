# Qwen3.5-9B and Gemma 4 26B-A4B for Hermes

## Recommendation

Use **Qwen3.5-9B with lossless DFlash** for Hermes on this BC-250. It has the
better measured serving result, more memory margin, and the only held-out
quality result in this repository.

Gemma 4 26B-A4B is the better candidate for a separate, more capable machine
when model capability is the priority: it is a substantially larger MoE model.
That is an architectural inference, not a measured head-to-head agent-quality
result. Run the same agent and coding evaluation before selecting it solely for
quality.

| Measure | Qwen3.5-9B | Gemma 4 26B-A4B |
|---|---:|---:|
| Best measured decode on BC-250 | 72.39 tok/s, lossless DFlash | 57.12 tok/s, all Vulkan |
| Relative Qwen speed advantage | 27% | — |
| Quality evidence in this repository | HumanEval: 126/148, identical to AR | Tool and generated-code smoke only |
| Live long context | 64K, f16 target/draft KV | 64K, Q4 K/V |
| Speculation | Four-draft lossless DFlash | None |
| BC-250 operating margin | More favorable | Tight unified-memory budget |

The Qwen result is a completed held-out HumanEval run. The Gemma number is the
same saved 61-token Mac explanation prompt with 512 generated tokens and is a
serving measurement, not an accuracy benchmark. Both have a configured 64K
Hermes window, but neither experiment establishes long-context quality.

Gemma initially measured 33.06 tok/s with four CPU-resident expert layers.
The final all-Vulkan setup with a Q4 KV cache reached 57.12 tok/s. The upstream
Vulkan path has no equivalent of the Mac runtime's SSD/LFU expert cache; an
experimental expert-pool build measured 12.94 tok/s at 64K Q8 and could not
start at 64K Q4 within the unified-memory allocation. The live Gemma service
therefore uses no CPU expert layers and no SSD expert pool.

Sources: [Qwen final results](bc250-final.md),
[Gemma BC-250 results](gemma-bc250.md), and
[Gemma deployment record](hermes-gemma-bc250-setup.json).
