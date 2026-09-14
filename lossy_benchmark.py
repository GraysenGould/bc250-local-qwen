"""Paired HumanEval chat evaluation and interactive lossy DFlash decoding."""
import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import subprocess
import time

import mlx.core as mx
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler
from huggingface_hub import snapshot_download
from dflash_mlx.engine.events import SummaryEvent, TokenEvent
from dflash_mlx.generate import generation_tps_from_summary
from dflash_mlx.runtime import get_stop_token_ids, stream_dflash_generate
from dflash_mlx.runtime.bundle import load_runtime_bundle
from dflash_mlx.runtime.context import build_offline_runtime_context
from humaneval_sandbox import load_tasks, score
from relaxed_dflash import POLICIES, RelaxedDFlash

ROOT = Path(__file__).resolve().parent
TARGET = "mlx-community/Qwen3.5-9B-4bit"
TARGET_REV = "8b2b98c00a6b4d291155e4890773ca8f769aee53"
DRAFT_REV = "5fc3b3d474760f18c516db87d84c37edbfd3ede6"


def load_bundle():
    mx.set_cache_limit(1024**3)
    ctx = build_offline_runtime_context(verify_mode="adaptive")
    return load_runtime_bundle(model_ref=snapshot_download(TARGET, revision=TARGET_REV),
        draft_ref=str(ROOT / "models/Qwen3.5-9B-DFlash-compat"),
        draft_quant="w4:gs64", verify_config=ctx.verify, lazy=False)


def generate(bundle, messages, policy, limit=512, block=16, live=False):
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    ids = bundle.tokenizer.apply_chat_template(messages, tokenize=True,
        add_generation_prompt=True, enable_thinking=False, thinking_mode="disabled")
    stops = set(get_stop_token_ids(bundle.tokenizer))
    protected = stops | set(bundle.tokenizer.all_special_ids)
    verifier = RelaxedDFlash(**POLICIES.get(policy, POLICIES["strict"]), protected_ids=protected)
    mx.random.seed(0)
    mx.reset_peak_memory()
    start = time.perf_counter()
    generated, summary, stopped = [], None, False
    first_token = None
    detok = bundle.tokenizer.detokenizer
    detok.reset()
    with verifier:
        if policy == "ar":
            for response in stream_generate(bundle.target_model, bundle.tokenizer, ids,
                    max_tokens=limit, sampler=make_sampler(temp=0)):
                first_token = first_token or time.perf_counter()
                generated.append(int(response.token))
                if live:
                    print(response.text, end="", flush=True)
            tps = response.generation_tps
        else:
            for event in stream_dflash_generate(target_model=bundle.target_model,
                    target_ops=bundle.target_ops, tokenizer=bundle.tokenizer,
                    draft_model=bundle.draft_model, draft_backend=bundle.draft_backend,
                    prompt_tokens_override=ids, max_new_tokens=limit, block_tokens=block,
                    stop_token_ids=list(stops),
                    runtime_context=build_offline_runtime_context(verify_mode="adaptive")):
                if isinstance(event, TokenEvent) and not stopped:
                    first_token = first_token or time.perf_counter()
                    generated.append(event.token_id)
                    stopped = event.token_id in stops
                    if live and not stopped:
                        detok.add_token(event.token_id)
                        print(detok.last_segment, end="", flush=True)
                elif isinstance(event, SummaryEvent):
                    summary = event
            if summary is None:
                raise RuntimeError("Missing DFlash summary")
            tps = generation_tps_from_summary(summary) * len(generated) / summary.generation_tokens
    elapsed = time.perf_counter() - start
    if live and policy != "ar":
        detok.finalize()
        print(detok.last_segment, end="", flush=True)
    return dict(policy=policy, settings=POLICIES.get(policy),
        text=bundle.tokenizer.decode(generated, skip_special_tokens=True),
        token_ids=generated, tokens=len(generated), decode_tps=tps,
        wall_seconds=elapsed, ttft_seconds=first_token-start if first_token else None,
        peak_gb=mx.get_peak_memory()/1e9, prompt_tokens=len(ids), max_tokens=limit,
        reached_limit=len(generated)>=limit and not stopped,
        relaxed_tokens=verifier.relaxed, regret_spent=verifier.spent,
        summary=asdict(summary) if summary else None,
        sha256=hashlib.sha256(json.dumps(generated).encode()).hexdigest(),
        target=TARGET, target_revision=TARGET_REV, draft_revision=DRAFT_REV,
        draft_quant="w4:gs64", block=block, temperature=0, thinking=False,
        versions={name: importlib.metadata.version(name) for name in ("mlx", "mlx-lm", "dflash-mlx")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policies", nargs="+", default=["ar", "strict", "asd8", "gap1", "gap2"],
                        choices=["ar", *POLICIES])
    parser.add_argument("--split", choices=["dev", "heldout", "all"], default="dev")
    parser.add_argument("--count", type=int)
    parser.add_argument("--offset", type=int, default=0,
                        help="Skip this many tasks within the fixed split; preserves a fresh validation tail")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--block", type=int, default=16)
    parser.add_argument("--output", default="results/lossy-dev.jsonl")
    parser.add_argument("--prompt")
    parser.add_argument("--chat", action="store_true")
    args = parser.parse_args()
    bundle = load_bundle()
    if args.chat or args.prompt:
        messages = []
        while True:
            try:
                prompt = args.prompt or input("User: ")
            except (EOFError, KeyboardInterrupt):
                break
            if prompt == "/exit" or not prompt:
                break
            messages.append({"role": "user", "content": prompt})
            row = generate(bundle, messages, args.policies[0], args.max_tokens, args.block, live=True)
            print(f"\n[{row['decode_tps']:.2f} tok/s; {row['relaxed_tokens']} lossy tokens; "
                  f"regret {row['regret_spent']:.3f}; NOT lossless]", flush=True)
            messages.append({"role": "assistant", "content": row["text"]})
            if args.prompt:
                break
        return
    tasks, digest = load_tasks()
    random.Random(20260914).shuffle(tasks)
    tasks = tasks[:16] if args.split == "dev" else tasks[16:] if args.split == "heldout" else tasks
    if args.offset < 0:
        raise ValueError("offset must be nonnegative")
    tasks = tasks[args.offset:]
    if args.count:
        tasks = tasks[:args.count]
    path = ROOT / args.output
    path.parent.mkdir(exist_ok=True)
    done = set()
    if path.exists():
        done = {(r["task_id"], r["policy"]) for r in map(json.loads, path.read_text().splitlines())}
    # Warm all paths on unrelated code, excluded from measured results.
    for policy in args.policies:
        generate(bundle, "Write a Python function that adds two integers. Code only.", policy, 32, args.block)
    monitor = None
    thermal = path.with_suffix(".thermal.jsonl").open("a")
    try:
        monitor = subprocess.Popen(["macmon", "pipe", "-s", "20000", "-i", "1000"],
                                   stdout=thermal, stderr=subprocess.DEVNULL)
        rng = random.Random(391)
        for task in tasks:
            policies = list(args.policies)
            rng.shuffle(policies)
            for policy in policies:
                if (task["task_id"], policy) in done:
                    continue
                prompt = ("Implement the Python function specified below. Return the complete function "
                    "and any necessary imports inside a single Python code block. Do not include tests "
                    "or explanations.\n\n" + task["prompt"])
                timestamp = time.time()
                row = generate(bundle, prompt, policy, args.max_tokens, args.block)
                row.update(task_id=task["task_id"], split=args.split, split_offset=args.offset, dataset_sha256=digest,
                           prompt=prompt, timestamp=timestamp, scoring=score(row["text"], task))
                with path.open("a") as handle:
                    handle.write(json.dumps(row)+"\n")
                print(json.dumps({k:row[k] for k in ("task_id", "policy", "tokens", "decode_tps",
                    "wall_seconds", "relaxed_tokens", "regret_spent", "reached_limit")} |
                    {"passed": row["scoring"]["passed"]}), flush=True)
    finally:
        if monitor is not None:
            monitor.terminate()
            monitor.wait(timeout=5)
        thermal.close()


if __name__ == "__main__":
    main()
