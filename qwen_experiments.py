"""Reproducible single-request MLX-VLM experiments and working speculative chat.

Exact modes keep the target unchanged. Experimental lossy MTP uses a bounded
logit gap: accept a proposal when log(p_best/p_proposal) <= gap. The normal
MTP rollback path retains the accepted prefix, including relaxed tokens.
This is deliberately NOT distribution preserving. Greedy, batch-size-one only.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import time
from types import MethodType

import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.generate import stream_generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.speculative.drafters import load_drafter, validate_drafter_compatibility
from mlx_vlm.speculative.common import speculative_stats_snapshot, speculative_stats_since

ROOT = Path(__file__).resolve().parent
TARGET = "mlx-community/Qwen3.5-9B-4bit"
TARGET_REVISION = "8b2b98c00a6b4d291155e4890773ca8f769aee53"
PROMPTS = {
    "prose": "Explain why speculative decoding can increase inference throughput in one concise paragraph.",
    "code": "Write a Python function merge_intervals(intervals) that merges overlapping closed intervals, returns sorted results, handles empty input, and does not mutate the input. Include five assert tests. Output only Python code.",
    "json": 'Return only valid JSON with keys primes (all prime integers below 30), squares (squares of integers 1 through 10), and gcd (greatest common divisor of 48 and 18).',
}


def configs():
    result = {"baseline": {"draft": None}}
    result["dflash-bf16"] = {"draft": "z-lab/Qwen3.5-9B-DFlash", "block": None}
    for precision in ("bf16", "q8", "q4"):
        path = ("Qwen3.5-9B-4bit-mtp-drafter" if precision == "bf16"
                else f"Qwen3.5-9B-mtp-{precision}")
        for block in (2, 3, 4, 5):
            result[f"mtp-{precision}-b{block}"] = {"draft": str(ROOT / "models" / path), "block": block}
    for block in (3, 4, 6, 8, 16):
        result[f"dflash-q4-b{block}"] = {"draft": str(ROOT / "models/Qwen3.5-9B-DFlash-q4"), "block": block}
    for block in (2, 3):
        for vocab in (16384, 32768, 65536):
            result[f"mtp-q4-b{block}-v{vocab}"] = {"draft": str(ROOT / "models/Qwen3.5-9B-mtp-q4"), "block": block, "vocab": vocab}
    for block in (2, 3, 4):
        for gap in (0.0, 0.25, 0.5, 1.0, 2.0):
            result[f"lossy-mtp-q4-b{block}-gap{gap}"] = {"draft": str(ROOT / "models/Qwen3.5-9B-mtp-q4"), "block": block, "gap": gap}
    return result


def trim_draft_vocabulary(draft, target, size):
    """Use a fixed token-ID prefix plus special tokens ONLY for draft argmax.

    Inspired by vocabulary-compression approaches; this simple fixed subset is
    not the trained language-aware selection in FastMTP. All target logits and
    target verification stay full-vocabulary. Missing tokens lower acceptance.
    """
    lm = getattr(target, "language_model", target)
    head = lm.lm_head
    ids = mx.array(list(range(size)) + list(range(248000, head.weight.shape[0])))
    weight, scales, biases = head.weight[ids], head.scales[ids], head.biases[ids]
    mx.eval(weight, scales, biases)
    original_bind = draft.bind

    def argmax(hidden):
        logits = mx.quantized_matmul(hidden, weight, scales, biases,
                                     transpose=True, group_size=head.group_size, bits=head.bits)
        return ids[mx.argmax(logits, axis=-1)]

    def bind(self, model):
        original_bind(model)
        self._greedy_argmax_fn = argmax
        return self

    draft.bind = MethodType(bind, draft)


class RelaxedMTP:
    def __init__(self, gap):
        if not math.isfinite(gap) or gap < 0:
            raise ValueError("gap must be finite and nonnegative")
        self.gap = gap
        self.relaxed = 0

    def __enter__(self):
        from mlx_vlm.speculative import mtp
        self.module = mtp
        self.original_verify = mtp._mtp_verify_target
        self.original_walk = mtp._mtp_acceptance_walk
        if self.gap == 0:
            return self

        def verify(*args, **kwargs):
            # Project once in the acceptance walk, instead of projecting both
            # an exact argmax here and full logits there.
            kwargs["sample_target_tokens"] = False
            return self.original_verify(*args, **kwargs)

        def walk(lm, verified, proposals, sampler, budget, **kwargs):
            if proposals.shape[0] != 1:
                raise ValueError("RelaxedMTP only supports batch size one")
            with mx.stream(mtp.generation_stream):
                logits = lm.speculative_logits_from_hidden(verified.hidden).astype(mx.float32)
                chosen = mx.argmax(logits, axis=-1)
                count = proposals.shape[1]
                proposed_logits = mx.take_along_axis(logits[:, :count, :], proposals[..., None], axis=-1)[..., 0]
                gaps = mx.max(logits[:, :count, :], axis=-1) - proposed_logits
            mx.eval(chosen, gaps)
            draft = proposals[0].tolist()
            target = chosen[0].tolist()
            accepted = 0
            output = []
            for pos, (token, gap) in enumerate(zip(draft, gaps[0].tolist())):
                if token == target[pos] or (self.gap > 0 and gap <= self.gap):
                    accepted += 1
                    if len(output) < budget:
                        self.relaxed += int(token != target[pos])
                        output.append(token)
                else:
                    output.append(target[pos])
                    break
            else:
                output.append(target[count])
            return accepted, output[:budget]

        mtp._mtp_verify_target = verify
        mtp._mtp_acceptance_walk = walk
        return self

    def __exit__(self, *exc):
        self.module._mtp_verify_target = self.original_verify
        self.module._mtp_acceptance_walk = self.original_walk


def run(model, processor, messages, draft, kind, block, max_tokens, gap=None, live=False):
    prompt = apply_chat_template(processor, model.config, messages, num_images=0,
                                 enable_thinking=False, thinking_mode="disabled")
    tokenizer = getattr(processor, "tokenizer", processor)
    tokenizer.stopping_criteria.reset(model.config.eos_token_id)
    kwargs = dict(max_tokens=max_tokens, temperature=0, top_p=1, top_k=0, min_p=0)
    if draft is not None:
        kwargs.update(draft_model=draft, draft_kind=kind, draft_block_size=block)
    snapshot = speculative_stats_snapshot(draft) if draft is not None else None
    from contextlib import nullcontext
    ctx = RelaxedMTP(gap) if gap is not None else nullcontext()
    tokens, chunks = [], []
    mx.random.seed(0)
    mx.reset_peak_memory()
    started = time.perf_counter()
    with ctx as relaxed:
        for chunk in stream_generate(model, processor, prompt, **kwargs):
            chunks.append(chunk.text)
            # The final length-stop event repeats the last token; EOS-stop
            # carries a new EOS token. Record each generated position once.
            if chunk.token is not None and chunk.generation_tokens > len(tokens):
                tokens.append(chunk.token)
            if live:
                print(chunk.text, end="", flush=True)
    elapsed = time.perf_counter() - started
    rounds, accepted, drafted = speculative_stats_since(draft, snapshot) if draft is not None else (None, None, None)
    if draft is not None and not rounds:
        raise RuntimeError("Drafter supplied but no speculative rounds recorded")
    return dict(text="".join(chunks), token_ids=tokens, tokens=chunk.generation_tokens,
                decode_tps=chunk.generation_tps, prompt_tokens=chunk.prompt_tokens,
                prompt_tps=chunk.prompt_tps, wall_seconds=elapsed,
                peak_gb=mx.get_peak_memory()/1e9, rounds=rounds, accepted=accepted, drafted=drafted,
                relaxed_tokens=relaxed.relaxed if relaxed else 0,
                sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", default=["baseline", "mtp-bf16-b3", "mtp-q4-b3"])
    parser.add_argument("--prompts", nargs="+", default=["prose", "code"], choices=list(PROMPTS))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--output", default="results/mlx-sweep.jsonl")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--prompt")
    parser.add_argument("--shuffle", action="store_true")
    args = parser.parse_args()
    options = configs()
    for key in args.configs:
        if key not in options:
            parser.error(f"Unknown config {key}. Choices: {', '.join(options)}")
    if (args.chat or args.prompt) and len(args.configs) != 1:
        parser.error("Select one config for chat or a single prompt")
    model, processor = load(TARGET, revision=TARGET_REVISION)
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    jobs = []
    rng = random.Random(17)
    for repeat in range(1 if args.chat or args.prompt else args.repeat):
        order = args.configs[:]
        if args.shuffle:
            rng.shuffle(order)
        jobs.extend((key, repeat) for key in order)
    for key, repeat in jobs:
        spec = options[key]
        draft, kind = load_drafter(spec["draft"]) if spec["draft"] else (None, None)
        if draft is not None:
            validate_drafter_compatibility(model, draft, kind)
        if spec.get("vocab"):
            trim_draft_vocabulary(draft, model, spec["vocab"])
        gap = spec.get("gap")
        if gap is not None:
            print(f"EXPERIMENTAL LOSSY acceptance: logit gap <= {gap}", flush=True)
        if args.chat or args.prompt:
            messages = []
            while True:
                try:
                    message = args.prompt if args.prompt else input("User: ")
                except (EOFError, KeyboardInterrupt):
                    break
                if not message or message == "/exit":
                    break
                messages.append({"role": "user", "content": message})
                row = run(model, processor, messages, draft, kind, spec.get("block"), args.max_tokens, gap, live=True)
                print(f"\n[{key}: {row['decode_tps']:.2f} tok/s; {row['rounds']} speculative rounds; {row['relaxed_tokens']} relaxed tokens]", flush=True)
                messages.append({"role": "assistant", "content": row["text"]})
                if args.prompt:
                    break
        else:
            print(f"Warming {key}", flush=True)
            run(model, processor, PROMPTS[args.prompts[0]], draft, kind, spec.get("block"), 32, gap)
            for name in args.prompts:
                row = run(model, processor, PROMPTS[name], draft, kind, spec.get("block"), args.max_tokens, gap)
                row.update(config=key, prompt_name=name, prompt=PROMPTS[name], repeat=repeat,
                           target=TARGET, settings=spec, mlx=importlib.metadata.version("mlx"),
                           mlx_vlm=importlib.metadata.version("mlx-vlm"), timestamp=time.time())
                with output.open("a") as handle:
                    handle.write(json.dumps(row) + "\n")
                print(json.dumps({k: v for k, v in row.items() if k not in ("text", "token_ids", "prompt", "settings")}), flush=True)
        del draft
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()
