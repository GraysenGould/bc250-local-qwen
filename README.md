# Local inference on Apple Silicon

## Gemma 4 26B-A4B: ready to run

Gemma uses Q4 weights, Q8 KV storage, and a fixed 6 GiB expert cache backed by
SSD. On this M5 Air with 16 GiB RAM, a complete 513-token answer measured
**28.30 decode tokens/s**. An optional 8 GiB expert cache measured **30.18 tokens/s**.
These are single measured runs after warmup, on AC power with a short prompt
and 32K configured context; they do not represent a filled 32K context.

```sh
./run-gemma.sh --chat-prompt "Explain how a hash table handles collisions." --max-new 256
# Optional larger expert cache:
./run-gemma.sh --expert-cache-slots 85 --chat-prompt "Your prompt" --max-new 256
```

- [Setup and Q8 implementation](gemma/README.md)
- [Measured results and limitations](results/gemma/README.md)
- [Initial research](GEMMA4_EXPERT_CACHE_RESEARCH.md)

Dynamic expert-cache capacity changes are deferred. The older Qwen experiments
below remain paused.

---

# Qwen3.5-9B inference experiments

Apple Silicon / MLX experiments covering exact native MTP, DFlash, draft
quantization, lossy verification, power and temperature measurements.

## Status: paused at the user's request

No benchmark or temperature-monitor process is intentionally left running.
The latest 100-problem final-test run was stopped before completion. There are
46 complete three-way HumanEval comparisons plus two saved rows for problem 47.
All raw rows are preserved; summaries exclude the unmatched rows.

| Mode | HumanEval passes / 46 | Aggregate decode tok/s |
|---|---:|---:|
| Qwen3.5-9B 4-bit, autoregressive | 35 | 19.61 |
| Strict DFlash | 38 | 42.93 |
| Lossy DFlash, target logit gap 1 | 41 | 48.80 |

Lossy gap1 achieved **13.7% higher decode throughput** and **12.8% higher
end-to-end completion throughput** than strict DFlash on these completed pairs.
This is a **partial, chat-adapted HumanEval** result, thinking off, greedy,
maximum 512 output tokens, original tests. Some output copies prompt text via
CopySpec; these rates are not an estimate for all chat or coding workloads.
The two unmatched rows are HumanEval/36: AR passed and gap1 failed; the strict
row was interrupted. They are retained, not hidden, and are excluded solely
because the three-way comparison is incomplete.

An earlier ASD-style verifier was rejected: 34/48 passes versus 41/48 AR,
a **17.1% relative score loss**, exceeding the requested 5–10% tolerance.
The newer gap1 result has no measured aggregate score loss on the completed
subset, but is still lossy and does not establish a bound on SWE-bench, other
benchmarks, longer contexts, or sampling.

## Start here

- [Full original experiment log](SPECULATIVE_DECODING_LOG.md)
- [Lossy research, implementation, results and handoff](LOSSY_DECODING_LOG.md)
- [Partial final comparison versus AR](results/lossy-final.md)
- [Partial final comparison versus strict DFlash](results/lossy-final-vs-strict.md)
- [Rejected ASD validation](results/lossy-asd-validation.md)

Exact/native MTP launcher: `./run-qwen-mlx-fast.sh`.
Strict-verification DFlash launcher: `./run-qwen-dflash-fast.sh`.
Experimental lossy launcher: `./run-qwen-lossy.sh` (gap1).
Strict DFlash's numerical results can differ from autoregressive decoding;
do not equate target verification with bitwise parity in this runtime.

## Setup on Apple Silicon

Python 3.12 and sufficient unified RAM are required. Experiments used Apple M5,
16 GiB RAM. Model weights and environments are intentionally not in Git.

```sh
python3.12 -m venv .venv-dflash
.venv-dflash/bin/python -m pip install -r requirements-dflash-experiments.txt
# Fetch pinned target/draft and prepare the local compatibility metadata:
.venv-dflash/bin/python dflash_experiments.py --modes adaptive --blocks 16 \
  --prompts json --max-tokens 16 --output results/setup-smoke.jsonl
./run-qwen-lossy.sh
```

The base target is `mlx-community/Qwen3.5-9B-4bit`; the DFlash draft is
`z-lab/Qwen3.5-9B-DFlash`, quantized to 4 bits. Revisions and separate native-MTP
environment/setup instructions are in the logs. Install `macmon` for sensor
logging when running the benchmark helpers.

## Resume only when wanted

This skips saved task/policy pairs and reruns the interrupted strict row before
continuing through the remaining fixed split. Resume with the same settings.
Timing across a pause/new thermal session is not one continuous measurement.

```sh
.venv-dflash/bin/python lossy_benchmark.py --split heldout --offset 48 \
  --policies ar strict gap1 --output results/lossy-final.jsonl
.venv-dflash/bin/python summarize_lossy.py results/lossy-final.jsonl \
  --output results/lossy-final.md
.venv-dflash/bin/python summarize_lossy.py results/lossy-final.jsonl \
  --baseline strict --output results/lossy-final-vs-strict.md
```

The planned repeated prose/code/JSON comparison was **not run** before the pause.
Its helpers are `compare_lossy_workloads.py` and `summarize_lossy_workloads.py`.

## Safety and tests

HumanEval-generated code executes in a macOS Seatbelt sandbox with network,
user-file reads, file writes and child processes denied; CPU/time limits apply.
Do not remove the sandbox to make this run on another OS. Use a suitably
isolated container when porting. All 164 canonical solutions passed the sandbox
check; 14 new verifier/reporting unit tests passed. No further benchmarks ran
after the user's pause request.

```sh
.venv-dflash/bin/python -m unittest test_relaxed_dflash.py test_lossy_reporting.py
.venv-dflash/bin/python humaneval_sandbox.py
```

The original HumanEval dataset is included under its upstream MIT license in
`data/LICENSE.human-eval`; provenance and checksum are pinned in the lossy log.
Results include unsuccessful and invalid historical smoke runs, clearly labeled
in the logs. Do not pool every JSONL file into a single result.
