# Compact handoff: Gemma 4 local inference

## User decisions

- Build Gemma 4 26B-A4B locally on this 16 GiB M5 Air using SSD-backed expert caching and Q8 KV.
- Fixed-cache baseline was committed/pushed first: `ccfea77` on `origin/main`.
- Dynamic expert capacity is now implemented, including capacity above 8 GiB when memory permits.
- User shortened the thermal test from 30 minutes to a couple of minutes after it was already warm. We completed the active 16K prompt, took a final short probe, and stopped. Recorded session: 8.81 minutes including setup/cooldown.
- User explicitly declined the real near-256K prompt test because it would take too long. Do not launch it automatically. Explain latency from measured prefill instead.
- Older Qwen experiments remain paused. No model or thermal-monitor process is intentionally left running.

## Run and setup

```sh
./run-gemma.sh --chat-prompt "Your prompt" --max-new 256
GEMMA_MEMORY_GIB=10 ./run-gemma.sh --chat-prompt "Your prompt" --max-new 256
GEMMA_DYNAMIC_CACHE=0 ./run-gemma.sh --chat-prompt "Your prompt" --max-new 256
python3 gemma/setup.py --skip-model --test
```

Dynamic defaults: Q8 KV, 262,144 context limit, maximum 128 slots/layer, automatic budget ~11.25 GiB, LFU, 128-token prefill chunks. Fixed mode defaults back to 64 slots and 32K context. FP16 requires fixed mode. Budget can be lowered with `GEMMA_MEMORY_GIB`.

## Implementation and verification

- Runtime source/build: ignored `.gemma-runtime/`; installed model: ignored `models/gemma4.gturbo`.
- Pinned upstream runtime: `4c6db1e698ea861609109d4bc517410ff302af46`; model revision: `0d77464eeb233a2da68ebf9d7dc4edaac7db956d`.
- Tracked implementation is two sequential patches in `gemma/patches/`. Setup applies them and checks `.q8-ready.json` / `.dynamic-ready.json` stamps. If modifying runtime source, update the corresponding patch/stamp, not just ignored source.
- Dynamic controller uses projected KV/common/workspace/transient allocations, actual private+mapped residency, and macOS pressure. Shrink promptly; regrow four slots after 30 quiet seconds with eight slots of estimated headroom. Minimum 16 slots supports pipelined prefill.
- Resizing only at drained token/chunk boundaries. Shrink retains hot buffers and releases discarded allocations; global Q8 history grows in 4K increments. Local ring stays at 1,304 rows.
- Full 256K KV+shared workspace capacity: ~3.79 GiB. Synthetic test allocated that capacity and checked GPU attention reading the entire history.
- 39 focused tests passed. Setup handles the Swift 6.4 CLT TestingMacros loader workaround. CLI reports separate prefill, TTFT, setup, and decode timings using monotonic timing.

## Results

`results/gemma/dynamic-thermal-v2/README.md`, `summary.json`, `thermals.png` and `thermals.pdf` are final. Earlier `dynamic-thermal*` tuning/aborted cases are labeled and excluded.

- 4,069 input tokens: 66.727 s prefill, 60.980 input tokens/s, TTFT 68.193 s; decode 21.018 tokens/s.
- 16,358 input tokens: 333.465 s prefill, 49.055 input tokens/s, TTFT 335.226 s; decode 11.700 tokens/s.
- Same short prompt and identical 512-token output: 31.234 tokens/s initially, 24.932 warm (20.2% slower). Both used 99 expert slots (~9.29 GiB capacity).
- Longer probes resized between 79 and 99 slots (~7.41–9.29 GiB).
- Peak average sensors: CPU 89.2°C, GPU 100.3°C; GPU settled near 76–78°C at roughly 1.1–1.2 GHz under sustained prefill. Peak system swap 1.17 GiB (already 0.74 GiB at start). Not an isolated thermal experiment.
- At the measured 16K prefill rate, 262,144 tokens would take ~89 minutes if rate stayed constant. Global attention grows with history, SSD misses can rise as expert capacity shrinks, and Q8 currently restores history into FP16 workspace. Actual full-context latency may be longer.
- Largest completed real input is now **32,741 tokens** after the subsequent user-requested 32K test. Synthetic full-capacity success is not full-model 256K quality/latency validation.

Plot tools are isolated in `.venv-gemma-tools`; direct dependencies pinned in `gemma/requirements-tools.txt`. Saved prompt JSONs/hash manifest are authoritative; creating new prompts from modified source changes their contents.

## Subsequent results-page and 32K work

- Consolidated charts/reference: `results/gemma/RESULTS.md`, linked from the root README Results section. Initial overview commit: `5de1d18`.
- User requested a separate 32K prefill after declining the full 256K run. It completed 32,741 input tokens in 681.607 s (48.035 input tokens/s); TTFT 683.155 s; 128-token continuation 7.653 tokens/s. Exit 0. Source/runtime unchanged.
- New raw results/progress chart: `results/gemma/dynamic-prefill-32k/`; accompanying sensors: `results/gemma/prefill-32k-sensors/`. The old cancelled 32K stage remains excluded from the earlier thermal report.
- Runtime maximum: 128 experts/layer, 12.012 GiB total expert capacity. An idealized 153 GB/s / ~2.16 GB of active weights per token gives ~70 tokens/s as a bandwidth-only yardstick. Actual all-resident speed is unmeasured; do not present the estimate as an achieved/expected rate.
- No real near-256K prompt should be launched without a new request. At the latest 32K rate, it would take ~91 minutes if speed stayed constant, and potentially longer.

- 32K sensor interior window: CPU 15.6% average across cores, GPU 99.1% active, machine-wide. CPU schedules/groups/streams experts; GPU does matrix math, attention and Q8 conversion. CPU offload benefit is unmeasured. 32K cache range was 75–99 slots (the earlier thermal session was 79–99).
