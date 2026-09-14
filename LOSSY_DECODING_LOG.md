# Lossy speculative decoding: Qwen3.5-9B on Apple M5

Date: 2026-09-14. This extends [the original run log](SPECULATIVE_DECODING_LOG.md).

**Latest status: PAUSED at the user's request.** ASD8 rejected after 48-problem
validation (17.1% relative score loss). The milder `gap1` run stopped with 46
complete three-way comparisons and two unmatched rows. Preliminary results and
resume instructions are in [README.md](README.md). Exact launchers unchanged.

## Objective and acceptance criterion

The user authorizes lossy decoding and a 5–10% degradation on LLM benchmarks.
Interpret this as **relative score loss**: an 80% baseline score may fall to
76% (5% relative) or 72% (10% relative), not automatically to 70%.
No decoding threshold implies a particular benchmark loss. Target 95% score
retention; 90% is the empirical lower limit for choosing an experimental preset.
Finite benchmark results cannot guarantee this limit on unseen tasks or SWE-bench.

## Research and choice

- [Leviathan et al., Fast Inference from Transformers via Speculative Decoding,
  Appendix A.5](https://proceedings.mlr.press/v202/leviathan23a.html): lenience
  relaxes verification. For our greedy implementation the practical gate is
  `target_logit(best) - target_logit(draft) <= gap`, equivalent to requiring
  `p(draft)/p(best) >= exp(-gap)` before greedy standardization. This is not the
  stochastic acceptance algorithm or its distribution guarantee.
- [A Practical Investigation of Training-free Relaxed Speculative
  Decoding](https://arxiv.org/html/2607.08690v1) compares CACTUS, mentored decoding,
  fuzzy/divergence, cascades, ensembles and contrastive methods. Its warning
  about methods relying on strong standalone drafters is relevant to our
  specialized MTP/DFlash drafts. Modeled speedups are not measurements on M5.
- [Revisiting Lossy Verification: Mechanisms, Trade-offs, and Failure
  Modes](https://arxiv.org/abs/2607.26627) examines truncation and collaborative
  verification, highlighting distribution distortion and overshoot. This is
  another reason to measure downstream correctness rather than acceptance alone.
- [Approximate Speculative Decoding (ASD)](https://arxiv.org/html/2608.03447v1)
  selects a contiguous prefix using target-logit regret, a block exception cap,
  and a request-wide regret budget. We implement its normalized local gate
  `regret / remaining_proposals <= 0.25`, budget 8, cap 2, plus strict protection
  for special/stop tokens. This adapts verification to DFlash/MLX, not a claim
  to reproduce the paper's runtime or results. The budget is not a correctness
  or complete-sequence likelihood guarantee.

## Implementation

No new model downloads are needed. Target remains the original
`mlx-community/Qwen3.5-9B-4bit`, revision
`8b2b98c00a6b4d291155e4890773ca8f769aee53`.
Draft remains `z-lab/Qwen3.5-9B-DFlash`, revision
`5fc3b3d474760f18c516db87d84c37edbfd3ede6`, quantized `w4:gs64`.
Use `.venv-dflash`: mlx 0.32.2, mlx-lm 0.31.3, dflash-mlx 0.1.8.
The previous log explains preparing `models/Qwen3.5-9B-DFlash-compat` and this
environment. No target weights or installed package files are modified.

`relaxed_dflash.py` installs request-scoped hooks into `engine.spec_epoch`:
capture already-computed verification logits, replace only the acceptance-length
calculation, and retain the engine's contiguous-prefix cache commit/rollback and
target-selected recovery token. It gathers two logits per proposal; no extra
target pass or full-vocabulary softmax. Single-thread, greedy, batch one only;
private hooks are version-checked and restored on exceptions. Gap/budget zero
dispatches to original token-ID verification, including ties. Stop and special
tokens cannot be accepted approximately.

Policies: `ar`, `strict`, `gap0.5`, `gap1`, `gap2`, `asd8`.
Gap 0.5/1/2 require target probability ratios at least 0.607/0.368/0.135.
These ratios are **not** estimates of benchmark degradation.

## Evaluation protocol

[HumanEval](https://github.com/openai/human-eval), pinned commit
`6d43fb980f9fee3c892a914eda09951f772ad10d`, 164 original problems/tests.
Custom chat wrapper requests a complete function in a single Python block;
thinking disabled, greedy, natural EOS, maximum 512 output tokens. This is a
chat-adapted local HumanEval pass@1, not an official model-card score or HumanEval+.
No tests or canonical solutions appear in model prompts. An extraction failure
counts as failure. Test outcomes, code, raw outputs, token IDs and timing saved.

Fixed shuffle seed 20260914: first 16 problems for discovery; remaining 148
held out for one chosen preset. Conditions interleaved per problem in a seeded
random order (391), warmups excluded, model loaded once, fresh request caches.
Compare both target-only AR and strict DFlash: prior experiments show small
runtime-dependent output differences, so strict DFlash is not silently treated
as identical to the AR baseline. Measure actual end-to-end time, decode TPS,
output lengths, changed outputs and accepted lossy tokens. macmon records
temperatures throughout to contextualize sustained versus cold-burst speeds.

`humaneval_sandbox.py` executes candidate code under macOS Seatbelt with default
deny, no network, no file writes, no fork/child processes, no reads of user files;
Python/system/Homebrew library reads allowed. It uses isolated Python, an empty
user environment, CPU/file-size/open-file/core limits and a five-second wall
timeout. macOS rejected address-space/data rlimits, so those are not claimed.
Before scoring, test blocked operations and all 164 canonical solutions.
This is local OS isolation, not a disposable VM; port to a container on Linux.

## Commands and chronological notes

```sh
.venv-dflash/bin/python -m unittest test_relaxed_dflash.py
.venv-dflash/bin/python humaneval_sandbox.py
.venv-dflash/bin/python lossy_benchmark.py --split dev \
  --policies ar strict asd8 gap1 gap2 --output results/lossy-dev.jsonl
```

- Ten verifier unit tests passed (ties/zero controls, prefix selection, persistent
  budget, block cap, normalized gate, special tokens, suppression, restoration,
  invalid settings).
- `results/lossy-smoke.jsonl` is an **invalid scoring smoke run**: Seatbelt
  initially blocked Python startup itself. It must not enter score/speed summaries.
  Startup required read access to the root directory itself (literal `/`, NOT
  recursive filesystem access). The sandbox was fixed before the actual dev run.
- Sandbox access probes passed and all 164 canonical solutions passed. Dataset
  SHA256: `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef`.
- Four reporting unit tests passed, including paired exclusion, relative score
  loss, aggregate throughput, and rejecting duplicate/incompatible results.

## Discovery results and frozen held-out choice

All 80 discovery rows completed. [Full report](results/lossy-dev.md).

| Policy | Passes / 16 | Aggregate decode tok/s | Total generation seconds |
|---|---:|---:|---:|
| AR | 14 | 24.00 | 137.96 |
| Strict DFlash | 14 | 57.35 | 63.58 |
| ASD budget 8, normalized gate .25, cap 2 | 14 | 62.69 | 59.70 |
| Gap 1 | 14 | 62.94 | 64.13 |
| Gap 2 | 15 | 63.83 | 65.74 |

**Freeze `asd8` before opening held-out results.** It is 9.3% faster in aggregate
decode TPS and 6.5% faster in end-to-end completion throughput than strict DFlash
on discovery, with unchanged aggregate score (one regression and one fix).
Gap 1/2 lose their apparent TPS advantage on total completion time because
some outputs become much longer. ASD also bounds cumulative request regret.
No statistical quality guarantee follows from 16 tasks; the held-out run will
compare AR, strict, and this single frozen candidate on the remaining 148 tasks.

HumanEval prompts encourage copying function signatures/docstrings: the runtime
uses CopySpec as well as DFlash. For example, 150 of roughly 300 output tokens
on HumanEval/63 were CopySpec proposals. These 50–100 tok/s examples do not
replace our earlier estimates for ordinary long-running chat or novel code.

```sh
.venv-dflash/bin/python lossy_benchmark.py --split heldout \
  --policies ar strict asd8 --output results/lossy-heldout.jsonl
.venv-dflash/bin/python summarize_lossy.py results/lossy-heldout.jsonl \
  --output results/lossy-heldout.md
.venv-dflash/bin/python compare_lossy_workloads.py --policies ar strict asd8
```

Held-out results: pending. Do not claim a 5–10% quality bound yet.

### Validation-stage revision (before evaluating the final 100 problems)

At 31 complete held-out problems, AR passed 26, strict DFlash 24, ASD8 21.
ASD8's 19.2% relative score loss versus AR is outside the user allowance;
its end-to-end gain versus strict is only about 2% at this checkpoint despite
higher TPS. This is evidence against recommending the discovery winner.

The first 48 of the original 148 held-out problems will therefore serve as
**validation**, not be advertised as an untouched final test. If ASD remains
below 90% AR score retention at 48, reject it and freeze `gap1` (already tested
on the original dev set with no changed pass/fail outcomes) for the remaining
100 untouched problems. No threshold tuning on those final 100 is permitted.
Added `--offset 48` to address that fixed tail. Preserve all unsuccessful ASD
results; do not merge them into the final candidate's score.

## Portable handoff / implementation checklist

On another Apple Silicon Mac, copy the helper scripts and requirements file,
then create the environment with `python3.12 -m venv .venv-dflash` and
`.venv-dflash/bin/python -m pip install -r requirements-dflash-experiments.txt`.
Run the existing adapter/setup path once:

```sh
.venv-dflash/bin/python dflash_experiments.py --modes adaptive --blocks 16 \
  --prompts json --max-tokens 16 --output results/setup-smoke.jsonl
.venv-dflash/bin/python -m unittest test_relaxed_dflash.py test_lossy_reporting.py
.venv-dflash/bin/python humaneval_sandbox.py
./run-qwen-lossy.sh
```

That first command downloads the pinned models, flattens draft `rope_theta`
and `block_size` metadata, and links its weights into the compatibility folder.
The lossy launcher now uses `gap1`, 2048-token response limit, thinking disabled.
It does not replace any exact launcher. The 512-token evaluation does not
establish quality at the launcher's longer response limit or conversation context.

Minimum files to transfer: `relaxed_dflash.py`, `lossy_benchmark.py`,
`humaneval_sandbox.py`, `dflash_experiments.py`, `run-qwen-lossy.sh`,
`requirements-dflash-experiments.txt`; add `summarize_lossy.py`,
`compare_lossy_workloads.py` and `test_*lossy*.py` / `test_relaxed_dflash.py`
for evaluation. Downloaded model caches need not be transferred.

On CUDA/Linux use a supported target/draft runtime and port the acceptance rule;
MLX and the macOS sandbox are not portable to Linux. Use an isolated, networkless
container for generated-code execution there. Preserve contiguous-prefix cache
rollback, target recovery tokens, special-token handling, exact zero-budget
fallback, and request-scoped budget state. Re-evaluate rather than assuming
these throughput or score results transfer across machines/frameworks.

## ASD validation outcome: rejected

Stopped the owned benchmark with SIGINT immediately after all 48 × 3 rows
were saved. Its next request had only begun prefill; no final-tail answer or score
was inspected. The benchmark's `finally` block stopped its own macmon process.
No unrelated process was stopped. The 144 rows remain at the historical path
`results/lossy-heldout.jsonl`, now explicitly validation rather than final test.
See [the validation report](results/lossy-asd-validation.md).

| Policy | Passes / 48 | Aggregate decode tok/s | Total generation seconds |
|---|---:|---:|---:|
| AR | 41 | 20.24 | 463.54 |
| Strict DFlash | 40 | 40.32 | 254.96 |
| ASD8 | 34 | 47.06 | 244.87 |

ASD8 lost **17.1% relative score versus AR** (15% versus strict) for just
4.1% higher end-to-end completion throughput versus strict. Reject this preset
under the user's 5–10% loss allowance. Its decode-TPS gain of 16.7% alone was
misleading because output lengths also grew. No claim that the paper is wrong:
our target, quantization, specialized draft, hardware and tasks differ.

**Freeze fallback `gap1` without further tuning**, based on the original dev
result. Its absolute regret gate is stricter than ASD8's maximum local gate
of 3.75 on a 15-proposal block. Unlike ASD8, plain gap1 has no cumulative
request budget; this limitation must remain explicit for long responses.

```sh
.venv-dflash/bin/python lossy_benchmark.py --split heldout --offset 48 \
  --policies ar strict gap1 --output results/lossy-final.jsonl
.venv-dflash/bin/python summarize_lossy.py results/lossy-final.jsonl \
  --output results/lossy-final.md
.venv-dflash/bin/python summarize_lossy.py results/lossy-final.jsonl \
  --baseline strict --output results/lossy-final-vs-strict.md
.venv-dflash/bin/python compare_lossy_workloads.py --policies ar strict gap1
.venv-dflash/bin/python summarize_lossy_workloads.py results/lossy-workloads.jsonl
```

All 14 current verifier/reporting unit tests pass; scoring sandbox canonical
checks passed before the runs. Tiny MLX unit tests were rerun once near the end
of ASD validation (0.525 seconds), so that validation timing is not perfectly
isolated. No GPU unit tests will run concurrently with the final benchmark.

## User-requested pause and upload

Stopped the active final benchmark with SIGINT; its cleanup stopped macmon.
No more model benchmarks were run after this request. The planned old-prompt
prose/code/JSON repeat remains unrun. The experimental code and all historical
result artifacts are retained, including invalid smoke runs labeled above.

The interrupted final run saved 140 rows: 46 complete three-way pairs, plus
AR/pass and gap1/fail for HumanEval/36. Strict verification on that problem
was interrupted. The partial summaries use the 46 complete pairs, **not** an
assertion that all saved gap1 outputs passed whenever AR passed. Including the
extra AR/gap1 pair alone gives 41/47 gap1 versus 36/47 AR; the main three-way
table excludes both unmatched rows consistently.

| Mode | Passes / 46 | Decode tok/s | Total completion seconds |
|---|---:|---:|---:|
| AR | 35 | 19.61 | 562.45 |
| Strict DFlash | 38 | 42.93 | 286.44 |
| Lossy gap1 | 41 | 48.80 | 253.94 |

Gap1: 13.7% higher decode TPS and 12.8% higher completion throughput versus
strict DFlash (95% paired bootstrap completion-speedup interval 1.011–1.265×).
Versus AR: 2.49× decode throughput, 2.21× completion throughput. These are
partial, task-specific results, not general sustained-chat rates. Prompt copying
contributes to the absolute speed. No broad 5–10% quality bound is established.

Resume manually with the exact command in README; existing rows are skipped.
Downloaded models, virtual environments, bytecode caches and empty transient
logs are excluded from the Git upload. Scripts, requirements, Markdown notes,
raw results/thermal samples and the small licensed benchmark dataset are included.
