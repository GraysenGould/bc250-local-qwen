# Qwen3.5-9B speculative-decoding run log

**New lossy-verification research/evaluation:** see [LOSSY_DECODING_LOG.md](LOSSY_DECODING_LOG.md).

## Goal

Run the existing local target, `mlx-community/Qwen3.5-9B-4bit`, with
speculative decoding and record reproducible performance results.

**Latest follow-up:** the full AC-power rerun is complete; it did not improve
sustained throughput in this session. See the AC-power section and
`results/ac-power-comparison.md`. Earlier battery measurements below are retained
as history, not replaced or pooled with AC results.

## Current result and recommended entry point

Run `./run-qwen-mlx-fast.sh`. It uses the unchanged 4-bit Qwen3.5-9B target,
a 4-bit native MTP head (131 MiB), one proposed token per round, and a reduced
draft-only vocabulary. Target verification remains full-vocabulary and exact
greedy. For code/structured output, try
`QWEN_CONFIG=mtp-q4-b3 ./run-qwen-mlx-fast.sh` (two proposed tokens, full draft
vocabulary). There is no universal fastest setting.

**Short-run screening:** the vocabulary-trimmed configuration reached **42.48
tok/s on prose**, versus 26.65 baseline and 34.72 original BF16 MTP in the
screening pass. This is 1.59× baseline / 1.22× the original MTP configuration;
it is also 26% above the earlier 33.801 number. Full-vocabulary 4-bit MTP at
block 3 reached 43.75 tok/s on the first 256 code tokens. These are single-run
screening measurements, NOT sustained medians.

**Repeated sustained comparison:** three rounds, shuffled configuration order
per round (seed 17), excluded 32-token warmup before each configuration, fresh
prompt caches, greedy decoding, thinking disabled, maximum 768 generated tokens.
All exact configurations finished at 100 prose / 477 code / 97 JSON tokens.
The machine was on battery; rates fell during back-to-back runs (even baseline
fell from about 26.7 to 23). No precise thermal/power cause was isolated and
no power settings were changed. Do not mix peak numbers with sustained medians.

| Configuration | Prose tok/s | Complete code tok/s | JSON tok/s |
| --- | ---: | ---: | ---: |
| Target only | 23.30 | 22.83 | 23.23 |
| Original BF16 MTP, block 3 | 24.44 | 31.17 | 36.03 |
| 4-bit MTP, block 2 | 28.43 | 29.59 | 32.55 |
| 4-bit MTP, block 3 | 25.94 | 32.02 | 37.94 |
| 4-bit MTP, block 2, trimmed draft vocabulary (default) | 28.74 | 30.90 | 33.57 |
| LOSSY 4-bit MTP, block 3, gap 1 | 27.34 | 33.44 | 37.84 |

The default is 1.23× / 1.35× / 1.45× the sustained target-only baseline across
these prompts; block 3 reaches 1.40× on code and 1.63× on JSON. Default MTP peak
MLX allocation was 6.41 GB, versus 6.73 GB for the original BF16 MTP. These are
MLX allocator peaks, not whole-system RAM measurements.

All four non-baseline exact configurations matched the baseline **token-for-token
in all 9 measured prompt/runs each**. Generated merge-intervals functions passed
seven independent cases plus non-mutation checks; JSON values were correct
(the scorer tolerates Markdown code fences). This is a tiny local check, **not
SWE-bench**, and not proof of universal bitwise identity across hardware/kernels
or equivalence to full-precision Qwen. The reference here is the existing
**4-bit target** with this runtime and greedy sampling.

Lossy gap 1 changed prose/code on every repeat: 5 / 8 non-argmax tokens per
answer respectively. It generated 117 prose / 523 code tokens instead of
100 / 477, so a small tokens/second gain is not necessarily a latency gain.
It passed these small functional probes, but has no broad quality guarantee;
it remains an explicit opt-in, not the default.

Full tables and raw output:

- `results/final-validation.md` and `results/final-validation.jsonl` — final
  repeated comparison, complete generated answers, exact token IDs and timings.
- `results/screening-summary.md`, `results/screening.jsonl`,
  `results/vocab-screening.jsonl` — short-run sweeps and corrected gap-zero run.
- `results/lossy-screening.jsonl` — relaxed gap sweep; see the gap-zero control
  correction below before interpreting that file.
- `results/dflash-screening-summary.md` and `results/dflash-screening.jsonl` —
  alternative-runtime screening, kept separate because its outputs differed.

The original measurements and chronological implementation details follow.

### Alternative speed option: adaptive DFlash

`./run-qwen-dflash-fast.sh` runs `z-lab/Qwen3.5-9B-DFlash` quantized to 4 bits,
using dflash-mlx 0.1.8, adaptive verification and block 16, with the same target
artifact. It is a useful code/structured-output option, not a universal winner.
Final medians from three rounds (same complete prompts, 768-token ceiling):

| Alternative runtime | Prose tok/s | Code tok/s | JSON tok/s |
| --- | ---: | ---: | ---: |
| Its own target-only baseline | 26.85 | 25.26 | 22.45 |
| Adaptive DFlash, 4-bit, block 16 | 21.36 | 34.11 | 62.33 |

That is 1.35× baseline on code and 2.78× on this predictable JSON task, but
slower on prose. Individual code runs ranged from 32.74 to 44.88 tok/s as
throughput changed under continued load. Do not advertise 44.88 as a sustained
guarantee, or generalize the JSON acceleration to ordinary code.

Prose and JSON matched this runtime's own AR baseline in 3/3 runs each; code
matched in 0/3, although every code answer passed the seven functional cases
and non-mutation checks. The alternative AR baseline itself differs from
MLX-VLM on prose/code, so these are within-runtime checks, not proof of parity
with the original setup. Exact target verification is still performed, but
**SWE-bench equivalence has not been established**.

`results/dflash-final-validation.md` and `.jsonl` contain the complete result.
Reproduce after installing the optional requirements listed below:

```zsh
./.venv-dflash/bin/python dflash_experiments.py \
  --modes baseline adaptive --blocks 16 --max-tokens 768 \
  --prompts prose code json --repeat 3 --shuffle \
  --output results/my-dflash-final.jsonl
./.venv-mlx/bin/python summarize_experiments.py results/my-dflash-final.jsonl \
  --baseline-config alt-baseline-b0 --output results/my-dflash-final.md
```

The seed-17 shuffle happened to leave baseline before adaptive in all three
two-configuration rounds; order/thermal bias remains a limitation. These small
benchmarks use only 26–57 input tokens and thinking disabled. Repository-sized
contexts, thinking mode, non-greedy sampling, concurrent users, and SWE-bench
were not evaluated. No claim of universal best settings is intended.

### Final verification / handoff

- `python -m unittest test_experiment_reporting test_relaxed_acceptance -v`:
  **10 tests passed**, including zero-gap exact-hook preservation, relaxed
  acceptance, token budget, exception cleanup, EOS normalization and JSON checks.
- Both final JSONL files have valid token-array lengths with no duplicated final
  event or post-EOS tail: 54 MLX-VLM rows and 18 alternative-runtime rows.
- Shell syntax and Python compilation checks passed.
- `run-qwen-mlx-fast.sh` two-turn chat: counted `1, 2, 3, 4, 5`, then correctly
  answered `5` from history; reported 7 and 1 speculative rounds, zero relaxed
  tokens.
- `run-qwen-dflash-fast.sh` three-turn chat: same count/history check plus `你好`;
  reported 2, 1, 1 speculative cycles, AR fallback false throughout. The first
  live test caught a streaming-decoder bug: this tokenizer's `detokenizer`
  property creates a new object per access. The runner now retains one stateful
  decoder per request. This was a live-display-only issue; benchmark text was
  decoded from saved complete token arrays and was unaffected.
- No inference server or benchmark job was left running. Models, isolated
  environments and raw results are retained for reuse. No target weights,
  installed library files, or system power settings were modified.

Suggested next evaluation on another machine: reproduce the short and sustained
comparisons separately, then test real repository-context prompts with a task
score. Do not infer SWE-bench preservation from these small output checks.

## Environment

### AC-power rerun requested by the user — 2026-09-14

Confirmed `pmset -g batt`: **AC Power**, battery 84%, charging at the start.
`pmset -g custom` reports `lowpowermode 0` for both AC and battery. No power
settings were changed. `pmset -g therm` reported no recorded thermal/performance
warning; this is not a measurement of GPU temperature or proof of no throttling.
During the rerun, `system_profiler SPPowerDataType` confirmed a connected 100 W
adapter and active charging. Subsequent `pmset` checks still showed AC power.
Read-only process/memory checks showed the benchmark alongside existing desktop
apps and about 1.4 GB of swap in use; no user apps were closed or altered.

Reran the full final battery comparison without changing inference code,
models, prompts, seeds, order, 768-token ceiling, three repeats, or warmup
protocol. Jobs run sequentially; raw outputs go to new files:

```zsh
./.venv-mlx/bin/python qwen_experiments.py \
  --configs baseline mtp-bf16-b3 mtp-q4-b2 mtp-q4-b3 \
    mtp-q4-b2-v32768 lossy-mtp-q4-b3-gap1.0 \
  --prompts prose code json --max-tokens 768 --repeat 3 --shuffle \
  --output results/ac-validation.jsonl
./.venv-dflash/bin/python dflash_experiments.py \
  --modes baseline adaptive --blocks 16 --max-tokens 768 \
  --prompts prose code json --repeat 3 --shuffle \
  --output results/dflash-ac-validation.jsonl
```

Compare AC and battery within the same configuration/runtime, not by pooling
their rows. These are sequential runs with uncontrolled device temperature and
background activity, not a causal isolation of AC power alone.

Completed all **72 measured runs** (54 MLX-VLM + 18 dflash-mlx). All token arrays
match the corresponding configuration's previous battery output, including
the deliberately lossy configuration; this does not make lossy output identical
to the target baseline. Every complete coding and JSON answer passed the same
small probes. Models, launchers and inference settings were not changed.

Selected medians, tok/s:

| Configuration / prompt | Battery | AC | Change |
| --- | ---: | ---: | ---: |
| MLX-VLM target only / code | 22.83 | 19.40 | -15.0% |
| Optimized MTP (default) / prose | 28.74 | 26.19 | -8.9% |
| Optimized MTP (default) / code | 30.90 | 28.11 | -9.0% |
| 4-bit MTP, block 3 / code | 32.02 | 28.59 | -10.7% |
| Adaptive DFlash / code | 34.11 | 29.79 | -12.7% |
| Adaptive DFlash / JSON | 62.33 | 55.80 | -10.5% |

AC did not eliminate the slowdown: first-round exact MTP code runs were around
40–42 tok/s, while later code runs were around 25–29. Even the target-only
baseline slowed from about 26 to 19–21. This does not prove that the charger
caused a regression; thermal state and desktop activity were not controlled.
Speculation still improved over the concurrent same-runtime baseline (default
MTP code 1.45×, DFlash code 1.58×), but absolute speed was lower than the previous
battery medians.

Files: `results/ac-validation.md`, `results/dflash-ac-validation.md`, their JSONL
inputs, and `results/ac-power-comparison.md` (all configurations, per-run ranges,
and cross-power token checks). Recreate the comparison with:

```zsh
./.venv-mlx/bin/python compare_power_runs.py \
  --pair results/final-validation.jsonl results/ac-validation.jsonl \
  --pair results/dflash-final-validation.jsonl results/dflash-ac-validation.jsonl \
  --output results/ac-power-comparison.md
```

#### Temperature follow-up requested during the rerun

The initial built-in checks did not expose temperatures. `sudo -n powermetrics
--samplers thermal,cpu_power,gpu_power -n 1 -i 1000` could not run because an
administrator password was required; no password was requested or privilege
setting changed. Installed the 1.9 MB Homebrew package **macmon 0.8.2** (one
formula, no service enabled), with automatic update and cleanup disabled.
[macmon's documentation](https://github.com/vladkens/macmon) describes its
non-root Apple Silicon sensor access and average CPU/GPU temperature fields.

After the full benchmark had stopped, three samples reported CPU averages
45.3–45.7°C and GPU averages 46.3–46.5°C. These are post-load readings, not the
temperatures during the earlier long comparison. `profile_inference_thermals.py`
records one-second sensor samples before, during and after three further coding
requests using the default MTP configuration. These diagnostic runs are kept
separate from the 72-run AC comparison:

```zsh
HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALL_CLEANUP=1 brew install macmon
macmon pipe -s 3 -i 1000
./.venv-mlx/bin/python profile_inference_thermals.py
```

Outputs: `results/thermal-samples.jsonl` and `results/thermal-inference.jsonl`.
The profile script refuses to overwrite existing sensor output; preserve or
rename it before another run. It stops only its own monitoring/benchmark child
processes and does not launch a background service.

**Measured temperatures:** 56 one-second samples, with five pre-load samples,
40 samples during the inference process, and 11 post-load samples. Pre-load
median was CPU **42.3°C**, GPU **43.0°C**. During inference the reported sensor
averages reached CPU **84.7°C**, GPU **99.7°C**; CPU peaked at **84.9°C** just
after process exit. About ten seconds after exit, readings were CPU 60.4°C /
GPU 62.5°C. These are averages reported by the sensor tool, not per-core maxima.

At >=99% GPU activity, the first qualifying sample showed 1,565 MHz at GPU
62.0°C, while the last showed 1,431 MHz at GPU 99.6°C and 99.98% activity.
This is consistent with a heat-related operating limit, but does not by itself
prove what caused the earlier long-run slowdown. The brief diagnostic, following
an idle interval, ran the default MTP code prompt at **44.20 / 44.22 / 44.12
tok/s**; it did not reproduce the longer benchmark's full speed decline.
These three diagnostic outputs matched the original target's tokens exactly
and passed the same local code probe. Do not pool them into sustained AC rates.

See `results/thermal-summary.md` for the temperature table and interpretation.
Final power check: still on AC, 93% battery, charging; Low Power Mode was not
changed. macmon 0.8.2 remains installed, but no profiler, inference job or
monitoring service was left running. Sensor installation happened only after
the full 72-run AC benchmark finished.

### Original environment

- Workspace: `/Users/graysengould/Dev/local-inference`
- Runtime: the project’s `.venv-mlx` environment (`mlx-vlm`)
- Target: `mlx-community/Qwen3.5-9B-4bit`
- Sampling for throughput comparisons: greedy (`--temperature 0`)
- Thinking: disabled, to measure answer-token decode rather than reasoning-token
  length.

## Original launchers (superseded by the optimization results below)

| Script | Drafter | Decode property |
| --- | --- | --- |
| `run-qwen-mlx-speculative-mtp.sh` | Native MTP head prepared from published standalone upstream tensors | Lossless: target verification before output |
| `run-qwen-mlx-speculative-dflash.sh` | `z-lab/Qwen3.5-9B-DFlash` | Lossless: target verification before output |
| `benchmark-qwen-mlx-speculative.sh` | Baseline, MTP, then DFlash | Reproducible greedy comparison |

The cached target declares `mtp_num_hidden_layers: 1`, but its MLX conversion
does not include `mtp.*` tensors. The preparation script obtains the published
verbatim 464 MiB MTP head from `guru87/Qwen3.5-9B-MTP` and uses MLX-VLM’s
architecture-specific splitter to create the drafter. The launcher uses a
three-token speculative block, matching the splitter default for one MTP layer.

## Commands

```zsh
cd /Users/graysengould/Dev/local-inference
chmod +x run-qwen-mlx-speculative-mtp.sh run-qwen-mlx-speculative-dflash.sh benchmark-qwen-mlx-speculative.sh

# Interactive native-MTP run (prepares the 464 MiB MTP head on first use)
./run-qwen-mlx-speculative-mtp.sh

# Interactive matched DFlash run (downloads the drafter on first use)
./run-qwen-mlx-speculative-dflash.sh

# Same-prompt, 512-token benchmark. Override with TOKENS=1024, etc.
./benchmark-qwen-mlx-speculative.sh
```

The original one-shot CLI prints `Speculative decoding:` with acceptance stats.
The new interactive runner instead prints the actual number of speculative
rounds and raises an error if a supplied drafter performed none. Loading a
draft alone is not evidence that it was used.

## Lossy speculative decoding assessment

**Correction (optimization pass, 2026-09-14):** The original assessment below
was too restrictive. Relaxed target acceptance is a real form of lossy
speculative decoding and does not require abandoning target verification or
running draft-only generation. The user authorized testing it. See the new
experiments below; the old paragraph is retained only as historical context.

Neither available MLX-VLM Qwen3.5 path exposes lossy acceptance. Both native
MTP and DFlash propose tokens, then the 9B target verifies them; that preserves
greedy target output. DFlash’s *draft-window* setting is sometimes described as
an approximation because the drafter sees less context, but it only lowers
acceptance / changes speed and does **not** make emitted output lossy—the target
still verifies every token.

I did not implement an unverified-token mode. It would no longer be speculative
decoding in the usual sense and would need a defined quality-evaluation gate
(for example, fixed prompts plus task scores) before it could be responsibly
compared. If an approximate mode is specifically wanted, benchmark it separately
as `draft-only generation`, not as a lossless speculative result.

I also checked llama.cpp's current Qwen3.5 MTP route. It is likewise a
target-verified `draft-mtp` implementation, not a lossy-acceptance mode. So
switching frameworks would add a large GGUF download without providing the
requested approximate-decode experiment. No unverified-token implementation was
added, because it would need bespoke target-cache handling and a quality gate;
otherwise it could report a speed number while silently degrading answers.

## Results

| Run | Command | Result |
| --- | --- | --- |
| Baseline | direct `mlx_vlm.generate` command in the fixed comparison | Works: 27.251 tok/s over 100 generated tokens |
| Native MTP smoke test | direct `mlx_vlm.generate` command below | Works: 14.315 tok/s, 30.0% draft acceptance |
| DFlash smoke test | direct `mlx_vlm.generate` command below | Works: 3.234 tok/s, 12.9% draft acceptance |

### Fixed 100-token comparison — 2026-09-14

Prompt: `Explain why speculative decoding can increase inference throughput in
one concise paragraph.`  All runs used the same 26-token prompt, greedy
sampling (`temperature=0`), thinking disabled, and emitted the same 100-token
answer.

| Mode | Decode tok/s | Relative to baseline | Peak memory | Acceptance |
| --- | ---: | ---: | ---: | --- |
| Baseline | 27.251 | 1.00× | 6.130 GB | n/a |
| Native MTP, block size 3 | 33.801 | 1.24× | 6.718 GB | 54.2% of drafted; about 2.08 output tokens/round including target token |
| DFlash | 24.687 | 0.91× | 9.839 GB | 40.1% of drafted; about 2.36 output tokens/round including target token |

**Original recommendation (superseded):** use `./run-qwen-mlx-speculative-mtp.sh`.
The later optimization pass below improves on this configuration.

### Exact verification commands used

```zsh
# DFlash smoke test
./.venv-mlx/bin/python -m mlx_vlm.generate \
  --model mlx-community/Qwen3.5-9B-4bit \
  --draft-model z-lab/Qwen3.5-9B-DFlash --draft-kind dflash \
  --prompt 'Reply with exactly: DFlash speculative decoding is active.' \
  --max-tokens 32 --thinking-mode disabled --temperature 0 --verbose

# Native MTP preparation and smoke test
./.venv-mlx/bin/python prepare-qwen-mtp-drafter.py
./.venv-mlx/bin/python -m mlx_vlm.generate \
  --model mlx-community/Qwen3.5-9B-4bit \
  --draft-model models/Qwen3.5-9B-4bit-mtp-drafter \
  --draft-kind mtp --draft-block-size 3 \
  --prompt 'Reply with exactly: Native MTP speculative decoding is active.' \
  --max-tokens 32 --thinking-mode disabled --temperature 0 --verbose
```

## References checked

- [MLX-VLM speculative-decoding documentation](https://github.com/Blaizzy/mlx-vlm/blob/main/README.md)
  identifies `--draft-model`, `--draft-kind`, and Qwen3.5 DFlash support, and
  states target verification is still performed.
- [dflash-mlx](https://github.com/bstnxbt/dflash-mlx) documents the exact
  matched pair `Qwen/Qwen3.5-9B` ↔ `z-lab/Qwen3.5-9B-DFlash`, and describes
  DFlash as lossless. Its published M5 Max 9B results are not a prediction for
  this machine, but give a useful reference protocol.
- [The MTP-head artifact](https://huggingface.co/guru87/Qwen3.5-9B-MTP) is the
  source used to supply the MTP weights omitted by the cached MLX conversion.

## Optimization pass — 2026-09-14

Hardware verified: Apple M5, 16 GiB unified RAM. Installed runtime: MLX 0.32.2,
MLX-VLM 0.7.0. Target weights remain the existing Qwen3.5-9B affine 4-bit.

Found and fixed an interactive integration error: the installed
`mlx_vlm.generate --chat` branch loads a drafter but never adds it to
`stream_kwargs`. Earlier one-shot benchmarks used speculation correctly;
the original interactive launchers did not. Both now use `qwen_experiments.py`,
which explicitly passes draft model/kind/block size and asserts nonzero rounds.

Research selected these candidates:

- Quantize only the MTP drafter to 4/8 bits and tune draft block size.
- Quantize DFlash from BF16 to 4 bits and tune block size.
- Test the separate [dflash-mlx runtime](https://github.com/bstnxbt/dflash-mlx),
  whose custom Metal kernels and recurrent rollback differ from MLX-VLM.
  Its README explicitly notes possible output differences from normal AR due
  to numerical dispatch, even with exact argmax verification.
- Test experimental relaxed MTP acceptance using a maximum target logit gap.
  This trades greedy output fidelity for acceptance. The normal MTP cache
  rollback retains precisely the accepted prefix. No installed library is
  modified: the two single-request MTP functions are replaced in-process only
  inside an explicit context manager. Temperature is fixed at zero.

[Recent research on lossy verification](https://arxiv.org/abs/2607.26627)
confirms that acceptance relaxation changes the decoding distribution and
requires quality measurements. Local token/text comparisons and small coding
checks will be reported; none are a substitute for SWE-bench.

New runner writes JSONL containing exact prompts, settings, token IDs, text,
timing, versions, acceptance counters, and relaxed-token counts under `results/`.
Each configuration gets an excluded 32-token warmup; measured prompts get fresh
caches. GPU inference jobs run sequentially.

### Additional methods implemented and screened

- Native MTP BF16, 8-bit and 4-bit; block sizes 2, 3 and 4. Block size includes
  the target/bonus position: block 2 proposes one token, block 3 proposes two.
- DFlash 4-bit in MLX-VLM, blocks 4 and 8; separate dflash-mlx 0.1.8 runtime,
  adaptive and ordinary DFlash verification, blocks 4, 8 and 16.
- Draft-only vocabulary restriction, inspired by
  [FastMTP](https://arxiv.org/abs/2509.18362). The experiment selects token IDs
  below 16,384 / 32,768 / 65,536 plus IDs from 248,000 to vocabulary end.
  This is a simple static subset, NOT FastMTP's trained language-aware dynamic
  vocabulary algorithm. The target's full vocabulary and verification are
  unchanged. Missing draft tokens can lower acceptance, especially outside
  English; they do not prevent the target from emitting those tokens.
- Actual lossy MTP: accept a proposed token if it is target argmax OR its target
  logit is within a configured gap of the best target logit. For example gap 1
  allows a proposal with probability at least exp(-1) times that of the best
  token (before any sampling transforms). Tested gaps .25, .5, 1, 2 at block 4,
  then gap 1 at the faster block 3. This changes output and has no SWE-bench
  equivalence guarantee. Quantizing only the draft is distinct from this:
  quantized drafts with exact acceptance still require target argmax agreement.

MTP file sizes: BF16 464 MiB, 8-bit 247 MiB, 4-bit 131 MiB. DFlash:
approximately 2.4 GiB BF16 versus 693 MiB at 4-bit. The target was not requantized.

Implementation corrections discovered during screening:

1. The stream's length-stop event repeats the final token. The recorder now
   stores each generated position once. Earlier 256-token screening arrays
   can contain 257 IDs; `summarize_experiments.py` normalizes those to `tokens`.
2. The first lossy gap-zero implementation accepted equal-logit ties and emitted
   two non-argmax tokens on the code prompt. **Exclude the gap-zero rows in
   `results/lossy-screening.jsonl` as an exactness control.** Zero now leaves the
   original verifier entirely untouched. The corrected rerun lives in
   `results/vocab-screening.jsonl`, matches the target, and emits zero relaxed
   tokens. Positive-gap measurements remain legitimate lossy measurements.
3. Current DFlash model metadata nests `rope_theta` and `block_size`, while
   dflash-mlx 0.1.8 expects top-level values. `dflash_experiments.py` creates a
   local metadata adapter with symlinks to the original BF16 weights and then
   quantizes the draft in memory. No installed package or cached weights were
   edited. The alternative runtime produced different output from its AR
   baseline; treat its speed results separately, not as proven token parity.
4. DFlash can report a committed speculative tail after the EOS token. The
   alternative runner now consumes that tail for cleanup but neither exposes
   nor counts it as output. Its decode rate is adjusted to the token count
   through EOS. The summarizer applies the same correction to older raw files
   and removes the visible EOS marker before JSON scoring. Consequently the
   early custom-kernel JSON figure of 106.61 becomes **105.52 tok/s**. Some
   apparent token mismatches were only this stop-marker artifact; the corrected
   comparisons still show substantive differences for coding answers.

### Custom-kernel experiment

The dflash-mlx code enables its custom verification projections by default on
dense models with at least 40 layers, but this target has 32. Added an explicit
`--force-verify-qmm` experiment that calls `install_verify_linears` in-process
and replaced 248 target projections. We did not change target weight values or
installed package files. This is **not** the recommended default.

Full-answer screening, normalized through EOS:

| DFlash mode | Prose tok/s | Code tok/s | JSON tok/s |
| --- | ---: | ---: | ---: |
| Adaptive block 4, ordinary kernels | 30.13 | 43.71 | 49.44 |
| Adaptive block 16, ordinary kernels | 28.87 | 44.46 | 75.69 |
| Adaptive block 4, forced custom kernels | 26.97 | 38.22 | 41.95 |
| Adaptive block 16, forced custom kernels | 25.21 | 40.39 | 105.52 |

These are single screening runs, not paired thermal-controlled medians. The
custom kernels helped the almost-all-accepted JSON block-16 case, but did not
help the code/prose cases. All complete coding/JSON answers passed the small
probes. JSON matched the alternative baseline's tokens after EOS normalization;
code did not. See `results/dflash-kernel-comparison.md` and its raw inputs
`results/dflash-qmm-screening.jsonl` / `results/dflash-full-screening.jsonl`.

```zsh
# Optional, experimental custom verification kernels:
./.venv-dflash/bin/python dflash_experiments.py \
  --modes baseline adaptive --blocks 4 16 --force-verify-qmm \
  --max-tokens 768 --prompts prose code json \
  --output results/my-kernel-experiment.jsonl

# General-purpose adaptive DFlash launcher (ordinary kernels):
./run-qwen-dflash-fast.sh
# Or select a smaller block:
./run-qwen-dflash-fast.sh --blocks 4
```

### Reproduce on another Apple Silicon machine

Copy this directory's Python scripts, shell launchers, and requirements files.
The large `models/`, virtual environments, and cache need not be copied. Use
Python 3.12 on macOS with Apple Silicon (these MLX paths are not CUDA/Linux
instructions). Run from the copied workspace:

```zsh
python3.12 -m venv .venv-mlx
./.venv-mlx/bin/python -m pip install -r requirements-mlx-experiments.txt
./.venv-mlx/bin/python prepare-qwen-mtp-drafter.py
./.venv-mlx/bin/python prepare-qwen-mtp-drafter.py --q-bits 4
./.venv-mlx/bin/python prepare-qwen-mtp-drafter.py --q-bits 8
chmod +x run-qwen-mlx-fast.sh
./run-qwen-mlx-fast.sh

# Single prompt; prints actual speculative-round count.
./run-qwen-mlx-fast.sh --prompt 'Write a Python binary search function.'

# Full-vocabulary 4-bit MTP, two proposed tokens per round.
QWEN_CONFIG=mtp-q4-b3 ./run-qwen-mlx-fast.sh

# Explicitly LOSSY experiment, NOT the default.
QWEN_CONFIG=lossy-mtp-q4-b3-gap1.0 ./run-qwen-mlx-fast.sh

# Final repeated comparison. Output is append-only; choose a fresh filename
# on reruns to avoid pooling independent experiments accidentally.
./.venv-mlx/bin/python qwen_experiments.py \
  --configs baseline mtp-bf16-b3 mtp-q4-b2 mtp-q4-b3 \
    mtp-q4-b2-v32768 lossy-mtp-q4-b3-gap1.0 \
  --prompts prose code json --max-tokens 768 --repeat 3 --shuffle \
  --output results/my-validation.jsonl
./.venv-mlx/bin/python summarize_experiments.py results/my-validation.jsonl \
  --output results/my-validation.md
./.venv-mlx/bin/python -m unittest test_relaxed_acceptance -v
```

For DFlash comparisons:

```zsh
./.venv-mlx/bin/python -m mlx_vlm.convert \
  --hf-path z-lab/Qwen3.5-9B-DFlash \
  --mlx-path models/Qwen3.5-9B-DFlash-q4 --quantize --q-bits 4 --q-group-size 64
./.venv-mlx/bin/python qwen_experiments.py \
  --configs baseline dflash-q4-b4 dflash-q4-b8 \
  --output results/my-dflash-vlm.jsonl

python3.12 -m venv .venv-dflash
./.venv-dflash/bin/python -m pip install -r requirements-dflash-experiments.txt
./.venv-dflash/bin/python dflash_experiments.py \
  --modes baseline adaptive dflash --blocks 4 8 16 \
  --max-tokens 256 --output results/my-dflash-runtime.jsonl
```

Versions used: Python 3.12.14, MLX 0.32.2, MLX-VLM 0.7.0,
transformers 5.17.0, huggingface-hub 1.31.0, tokenizers 0.23.2.
Alternative runtime: dflash-mlx 0.1.8 / mlx-lm 0.31.3.
Observed Hugging Face revisions (the optimized runner, MTP preparation and
alternative DFlash runner now pin these to prevent future artifact drift):

- Target: `8b2b98c00a6b4d291155e4890773ca8f769aee53`.
- `guru87/Qwen3.5-9B-MTP`: `6f392c0a0ba97eb878283c8e938297eaa31c4cb0`.
- `z-lab/Qwen3.5-9B-DFlash`: `5fc3b3d474760f18c516db87d84c37edbfd3ede6`.

The legacy BF16 DFlash launcher and optional MLX-VLM DFlash conversion command
still use the repository default; for strict reproduction download the pinned
DFlash snapshot first and use its local path. Hardware, thermal state, runtime
versions, context length and prompt content affect speed.

### If another agent receives ONLY this Markdown

This minimal CLI route reproduces 4-bit native MTP without any project scripts.
It does not include the custom vocabulary restriction or lossy acceptance:

```zsh
python3.12 -m venv .venv-mlx
./.venv-mlx/bin/python -m pip install \
  mlx==0.32.2 mlx-vlm==0.7.0 transformers==5.17.0 \
  huggingface-hub==1.31.0 tokenizers==0.23.2
./.venv-mlx/bin/hf download mlx-community/Qwen3.5-9B-4bit config.json \
  --revision 8b2b98c00a6b4d291155e4890773ca8f769aee53 \
  --local-dir models/Qwen3.5-9B-MTP-source
./.venv-mlx/bin/hf download guru87/Qwen3.5-9B-MTP mtp.safetensors \
  --revision 6f392c0a0ba97eb878283c8e938297eaa31c4cb0 \
  --local-dir models/Qwen3.5-9B-MTP-source
./.venv-mlx/bin/python -m mlx_vlm.split_mtp \
  --model models/Qwen3.5-9B-MTP-source --output models/Qwen3.5-9B-mtp-q4 \
  --q-bits 4 --q-group-size 64 --block-size 3
./.venv-mlx/bin/python -m mlx_vlm.generate \
  --model mlx-community/Qwen3.5-9B-4bit \
  --draft-model models/Qwen3.5-9B-mtp-q4 --draft-kind mtp --draft-block-size 2 \
  --temperature 0 --thinking-mode disabled --max-tokens 512 --verbose \
  --prompt 'Explain why speculative decoding can increase inference throughput in one concise paragraph.'
```

Do not assume this version's `--chat` forwards the draft: use one-shot generation
or implement a chat loop that passes `draft_model`, `draft_kind`, and
`draft_block_size` explicitly to `mlx_vlm.generate.stream_generate`. The full
runner in this workspace also implements vocabulary restriction, relaxed
acceptance, and the safeguards described above. On a CUDA machine, reuse the
experiment protocol and model identities but select a CUDA-compatible runtime;
MLX is the Apple Silicon implementation used here.
