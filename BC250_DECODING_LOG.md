# BC-250 Qwen3.5-9B decoding experiments

This is the Linux/Vulkan port of the repository's Apple/MLX experiments.
The objective is maximum single-request token throughput, with a maximum
**10% relative reduction in matched HumanEval passes** for a lossy recommendation.
No battery or temperature monitoring is used. Hardware overclocking was not changed.

## Reproducibility

Hardware, pinned model revisions/hashes, runtime commit and evaluation settings:
[environment](results/bc250-environment.json). Both downloaded GGUF files passed
[SHA-256 verification](results/bc250-model-verification.txt).

Runtime: llama.cpp commit `7cf1c54a96d4e950ffa614b94babf762803a8de7`, Vulkan/RADV
on the AMD BC-250. The target is Unsloth Qwen3.5-9B Q4_K_M; the 4-bit DFlash
GGUF is Anbeeld's conversion of the z-lab draft. These are different quantizations
and a different runtime from the Mac's MLX weights, so this is not a controlled
hardware-only comparison.

- [Lossy verifier patch](patches/llama-bc250-lossy.patch): process-scoped
  `BC250_LOSSY_GAP`, greedy only, finite target-logit regret bounded by the gap.
  Control/unknown and end-of-generation tokens cannot be relaxed. Accepted
  draft tokens enter the upstream sampler history and contiguous-prefix
  recurrent/KV rollback path. The unset/zero setting uses strict verification.
- [Vulkan experiment patch](patches/llama-bc250-vulkan-columns.patch): supports
  up to 16 vector-kernel columns, retaining the upstream eight-column dispatch
  limit by default. Opt in with `BC250_VK_VECTOR_COLS=16`. This does not itself
  relax token verification.
- [Native MTP preparation](prepare-bc250-mtp.py) downloads only the native head
  and appends its 15 tensors to the target, preserving all 427 original target
  tensors byte for byte. [MTP provenance](results/bc250-mtp-provenance.json).
- [Benchmark harness](bc250_experiments.py), [Linux scorer](bc250_sandbox.py),
  [reporting](summarize_bc250.py), [configuration files](configs/).

The Fedora userspace toolchain is installed locally by `setup-bc250.sh` without
sudo; `build-bc250.sh` builds the runtime. Model downloads are resumable:

```sh
python3 download_bc250.py \
  https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_K_M.gguf \
  models/Qwen3.5-9B-Q4_K_M.gguf 8
python3 download_bc250.py \
  https://huggingface.co/Anbeeld/Qwen3.5-9B-DFlash-GGUF/resolve/9bb5f9196eee5804fb7dd5c597726543989ee09f/qwen35-9b-dflash-Q4_K_M.gguf \
  models/qwen35-9b-dflash-Q4_K_M.gguf 4
python3 prepare-bc250-mtp.py
```

## Evaluation method

Same HumanEval data, shuffled split seed `20260914`, 16 development tasks and
148 held-out tasks as the Mac experiment. Same chat adaptation, thinking off,
greedy decoding, original tests, and maximum 512 generated tokens. The exact
thinking-off chat prefix was checked against the target's GGUF chat template.
No canonical solutions enter model prompts. The Linux scorer passed all 164
canonical solutions and denied host-file, file-write, network and fork probes.
It uses a pinned rootless Podman Python 3.12 image, no host mounts, no network,
a read-only filesystem, no capabilities, an unprivileged UID, and CPU, memory,
process-count and wall-time limits. Infrastructure failures abort evaluation.

Each model configuration runs serial requests with a separate excluded warmup.
Prompt caching is disabled (`cache_n=0`), GPU offload is complete, context is
4096, one slot, flash attention on and six CPU threads. Configuration batches
run sequentially; repeated workload runs rotate their order. Startup, download,
compilation, quantization and scoring time are excluded from inference timing.
All generated text, token IDs, timings, draft acceptance and test outcomes are
saved. The raw `relaxed_tokens` diagnostic counts verifier acceptance events;
it is not a guaranteed count of unique emitted tokens, because speculative
replay or an unused tail after EOS can be included. A resume with changed configuration, token limit or suite is rejected.

Decode throughput aggregates `(predicted_n - 1) / decode_seconds`, matching
llama.cpp's exclusion of the first token produced by prompt processing.
Completion throughput aggregates all output tokens over HTTP request wall time,
including prompt processing. Rates are ratios of totals, not means of per-task
rates. Only matched task/repeat pairs are compared. Lossy output lengths can
differ; these are actual generated-output rates, not identical token streams.

The quality gate is `candidate_passes * 10 >= baseline_passes * 9`. It measures
aggregate benchmark accuracy, not whether every baseline-passing task remains
correct. Passing this gate does not establish a bound on other workloads,
sampling, longer contexts, or general model quality. Strict target verification
is called lossless here; runtime floating-point differences can still change
outputs relative to serial greedy decoding.

## Speed screening and development

[Baseline microbenchmark](results/bc250-baseline-sweep.json): 128 prompt tokens
and 128 generated tokens, three repetitions, 4/6/12 threads, flash attention
on/off. Decode was 52.64–52.76 tok/s; prompt processing was 304–306 tok/s.
The thread/flash-attention differences were negligible for this microbenchmark.

[Workload screen](results/bc250-screen.md), [raw workload rows](results/bc250-screen.jsonl),
[development scores](results/bc250-dev.md), [raw development rows](results/bc250-dev.jsonl).
Screening uses the repo's prose/code/JSON prompts, capped at 512 tokens; some
code outputs are truncated. It should not be described as a natural-EOS study.
The final repeated workload comparison uses the original planned 768-token cap.

Findings before held-out validation:

- Ordinary decoding: about 51 tok/s on actual prompts and development tasks.
- Four-token strict DFlash: 74.06 tok/s and 14/16 development passes, versus
  51.08 tok/s and 14/16 for ordinary decoding.
- DFlash gaps 0.5, 1 and 2: 14, 15 and 14 development passes respectively.
- MTP with two draft tokens was its strongest mixed-workload setting, but
  strict MTP reached only 69.77 tok/s on development, with 14/16 passes.
- MTP gaps 2 and 4 scored 12/16: a 14.3% relative score reduction, rejected.
- DFlash gap 4 scored 13/16 at 75.50 tok/s, only 0.2% faster than gap 2 at
  75.37 tok/s. The small speed difference does not justify its lower score.
- The stock Vulkan small-batch vector path ends at eight tokens. Eight drafts
  plus a verification token cross that boundary. Extending the path improved
  eight-draft DFlash substantially, but small blocks remained faster overall;
  15 drafts became slower. The optional override is not the leading setting.
- N-gram speculation with eight drafts was slower overall than ordinary decoding.

Additional target quantizations are experiments, derived locally from the pinned
Q4_K_M weights, not fresh quantizations from BF16. Their quality must be measured
against the original Q4_K_M baseline. The output projection is retained:

```sh
for q in Q4_0 Q3_K_M; do
  .runtime/llama.cpp/build/bin/llama-quantize --allow-requantize --leave-output-tensor \
    models/Qwen3.5-9B-Q4_K_M-with-MTP.gguf \
    "models/Qwen3.5-9B-requant-$q.gguf" "$q" 6
done
```

The quantization speed probe did not identify a better decode configuration:
Q4_0 AR remained about 51 tok/s, and Q3_K_M AR fell to about 45 tok/s. Neither
DFlash variant beat the original target's decode throughput. These variants were rejected on speed
and were not given a HumanEval quality endorsement.

## Completed held-out validation

[Predeclared final plan](results/bc250-final-plan.json): original target, ordinary
AR, strict DFlash with four drafts, and DFlash gaps 1 and 2 with four drafts.
All four completed all 148 held-out tasks: **592 complete matched rows**.

| Configuration | Matched tasks | Passes | Decode tok/s | vs AR | Completion tok/s | Relative score loss | ≤10% loss |
|---|---:|---:|---:|---:|---:|---:|---|
| ar | 148 | 126 | 51.07 | 1.00× | 40.69 | 0.0% | PASS |
| dflash-b4-strict | 148 | 126 | 72.39 | 1.42× | 52.36 | 0.0% | PASS |
| dflash-b4-gap1 | 148 | 127 | 73.69 | 1.44× | 53.27 | -0.8% | PASS |
| dflash-b4-gap2 | 148 | 125 | 74.39 | 1.46× | 54.01 | 0.8% | PASS |

The fastest qualifying configuration is **dflash-b4-gap2**:
**74.39 decode tok/s**, 45.67% above ordinary decoding and
2.76% above strict DFlash. Its score is **125/148** against
**126/148** for AR: a **0.79% relative score reduction**. The
10% rule required at least 114 passes. Both lossy candidates qualified.

Strict DFlash matched the AR **token IDs on all 148/148 completions**. Gap 1
scored one more pass than AR, while gap 2 scored one fewer. These aggregate
scores do not mean every baseline-passing task remains correct: individual
regressions and fixes, changed outputs, draft acceptance, and exploratory paired
bootstrap score intervals are in [quality diagnostics](results/bc250-quality-details.json).
The final choice is the fastest measured candidate meeting the benchmark gate;
the intervals are not a formal proof of general non-inferiority.

## Repeated workloads and saved Mac comparison

Completed **36 requests**: prose, code and JSON, three repetitions for each of
four modes, 768-token cap, rotating configuration order. **0/36** requests
hit the cap. See [aggregate rates](results/bc250-workloads.md),
[per-prompt results](results/bc250-workloads-by-prompt.md), and
[raw repeated rows](results/bc250-workloads.jsonl).

The [Mac comparison](results/bc250-vs-mac.md) uses exactly the 46 tasks with
complete AR/strict/gap1 rows in the saved Mac final run. Its two unmatched rows
remain excluded solely for pairing, as in the original report. Differences in
runtime, quantization and tuned draft length preclude a hardware-only conclusion.

## Run and reproduce

```sh
./run-qwen-bc250-fast.sh
./run-qwen-bc250-fast.sh 'Write a Python function that merges intervals.'
./run-qwen-bc250-fast.sh --strict
./run-qwen-bc250-fast.sh --baseline
./run-qwen-bc250-fast.sh --gap 1
```

The launcher reads the completed audit and chooses its fastest qualifying lossy
configuration. It supports interactive history, `/clear`, `/exit`, and an optional
`--max-tokens` setting (default 512). It uses the same raw thinking-off prompt
format and greedy sampling as the benchmark. Longer generations/contexts have
not been quality-validated by this experiment. The server is local to 127.0.0.1
and is closed when the launcher exits; it refuses an already-occupied port.

```sh
python3 bc250_experiments.py --configs configs/bc250-final.json \
  --suite heldout --max-tokens 512 --output results/bc250-final-rerun.jsonl
python3 summarize_bc250.py results/bc250-final-rerun.jsonl
python3 bc250_experiments.py --configs configs/bc250-final.json \
  --suite workloads --repeat 3 --max-tokens 768 --output results/bc250-workloads-rerun.jsonl
```

## Verification

- All 164 canonical HumanEval solutions passed the Linux scorer; isolation probes
  were denied. Generated code ran only in the isolated container.
- Three reporting unit tests cover the relative 10% gate, aggregate-rate
  weighting and incomplete-pair exclusion.
- [Final integrity audit](results/bc250-audit.json): all 592 held-out and 36
  repeated workload rows present, no duplicate pairs, identical task sets,
  verified text hashes, correct token counts and disabled prompt-cache reuse.
- The selected launcher's interactive path was smoke-tested after benchmarking.
- All benchmark/server processes launched for this work have exited.

There are **903 saved measured generations** across screening (99), development
(176), held-out validation (592) and repeated workloads (36). Warmups are excluded.
Models, builds and server logs remain local/ignored by Git; reproducible settings,
patches, raw measurement rows and reports are in the repository.
