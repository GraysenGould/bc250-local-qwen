"""Compare the alternative dflash-mlx runtime on the same explicit prompts."""
import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import time

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx_lm import stream_generate as stock_generate
from dflash_mlx.engine.events import SummaryEvent, TokenEvent
from dflash_mlx.generate import generation_tps_from_summary
from dflash_mlx.runtime import get_stop_token_ids, stream_dflash_generate
from dflash_mlx.runtime.bundle import load_runtime_bundle
from dflash_mlx.runtime.context import build_offline_runtime_context

ROOT = Path(__file__).resolve().parent
TARGET = "mlx-community/Qwen3.5-9B-4bit"
PROMPTS = {
    "prose": "Explain why speculative decoding can increase inference throughput in one concise paragraph.",
    "code": "Write a Python function merge_intervals(intervals) that merges overlapping closed intervals, returns sorted results, handles empty input, and does not mutate the input. Include five assert tests. Output only Python code.",
    "json": 'Return only valid JSON with keys primes (all prime integers below 30), squares (squares of integers 1 through 10), and gcd (greatest common divisor of 48 and 18).',
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--modes", nargs="+", default=["baseline", "adaptive", "dflash"])
    p.add_argument("--blocks", nargs="+", type=int, default=[4, 8, 16])
    p.add_argument("--prompts", nargs="+", default=["prose", "code"])
    p.add_argument("--output", default="results/dflash-screening.jsonl")
    p.add_argument("--chat", action="store_true")
    p.add_argument("--prompt")
    p.add_argument("--force-verify-qmm", action="store_true",
                   help="Experimental: enable custom verify matmuls on this 32-layer target")
    p.add_argument("--shuffle", action="store_true")
    args = p.parse_args()
    mx.set_cache_limit(1024**3)
    # dflash-mlx 0.1.8 expects these fields at the top level. The current
    # z-lab config nests them; adapt metadata locally without changing weights.
    source = Path(snapshot_download("z-lab/Qwen3.5-9B-DFlash",
        revision="5fc3b3d474760f18c516db87d84c37edbfd3ede6", allow_patterns=["config.json", "*.safetensors"]))
    adapter = ROOT / "models/Qwen3.5-9B-DFlash-compat"
    adapter.mkdir(parents=True, exist_ok=True)
    config = json.loads((source / "config.json").read_text())
    config.setdefault("rope_theta", config["rope_parameters"]["rope_theta"])
    config.setdefault("block_size", config["dflash_config"]["block_size"])
    (adapter / "config.json").write_text(json.dumps(config, indent=2))
    for weight in source.glob("*.safetensors"):
        dest = adapter / weight.name
        if not dest.exists():
            dest.symlink_to(weight.resolve())
    context = build_offline_runtime_context(verify_mode="adaptive")
    target_path = snapshot_download(TARGET, revision="8b2b98c00a6b4d291155e4890773ca8f769aee53")
    bundle = load_runtime_bundle(model_ref=target_path, draft_ref=str(adapter),
                                 draft_quant="w4:gs64", verify_config=context.verify, lazy=False)
    if args.force_verify_qmm:
        from dflash_mlx.verify_linear import install_verify_linears
        count = install_verify_linears(bundle.target_model, enable_qmm=True)
        print(f"EXPERIMENTAL custom verification kernels: {count} target projections", flush=True)
    def run(messages, mode, block, limit, live=False):
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        ids = bundle.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   enable_thinking=False, thinking_mode="disabled")
        mx.reset_peak_memory()
        started = time.perf_counter()
        generated = []
        stopped = False
        stop_ids = set(get_stop_token_ids(bundle.tokenizer))
        if mode == "baseline":
            for response in stock_generate(bundle.target_model, bundle.tokenizer, ids, max_tokens=limit):
                generated.append(int(response.token))
                if live:
                    print(response.text, end="", flush=True)
            row = dict(decode_tps=response.generation_tps, tokens=response.generation_tokens)
        else:
            ctx = build_offline_runtime_context(verify_mode=mode)
            summary = None
            if live:
                detokenizer = bundle.tokenizer.detokenizer
                detokenizer.reset()
            for event in stream_dflash_generate(target_model=bundle.target_model,
                    target_ops=bundle.target_ops, tokenizer=bundle.tokenizer,
                    draft_model=bundle.draft_model, draft_backend=bundle.draft_backend,
                    prompt_tokens_override=ids, max_new_tokens=limit, block_tokens=block,
                    stop_token_ids=get_stop_token_ids(bundle.tokenizer), runtime_context=ctx):
                if isinstance(event, TokenEvent):
                    # A committed speculative block can contain a tail after
                    # EOS. Consume the iterator for cleanup, but don't expose
                    # or count those post-stop tokens as generated output.
                    if not stopped:
                        generated.append(event.token_id)
                        stopped = event.token_id in stop_ids
                        if live and not stopped:
                            detokenizer.add_token(event.token_id)
                            print(detokenizer.last_segment, end="", flush=True)
                elif isinstance(event, SummaryEvent):
                    summary = event
            if summary is None:
                raise RuntimeError("No DFlash summary returned")
            if live:
                detokenizer.finalize()
                print(detokenizer.last_segment, end="", flush=True)
            row = dict(summary=asdict(summary), decode_tps=generation_tps_from_summary(summary),
                       tokens=summary.generation_tokens)
            row["decode_tps"] *= len(generated) / row["tokens"]
            row["tokens"] = len(generated)
        row.update(text=bundle.tokenizer.decode(generated, skip_special_tokens=True), token_ids=generated,
                   sha256=hashlib.sha256(json.dumps(generated).encode()).hexdigest(),
                   wall_seconds=time.perf_counter()-started, peak_gb=mx.get_peak_memory()/1e9,
                   config=f"alt-{mode}-b{block}" + ("-qmm" if args.force_verify_qmm else ""),
                   force_verify_qmm=args.force_verify_qmm, prompt_tokens=len(ids), block=block,
                   runtime=importlib.metadata.version("dflash-mlx"), mlx_lm=importlib.metadata.version("mlx-lm"),
                   target=TARGET, draft_quant="w4:gs64")
        return row

    if args.chat or args.prompt:
        messages=[]
        while True:
            try:
                message=args.prompt or input("User: ")
            except (EOFError, KeyboardInterrupt):
                break
            if not message or message=="/exit":
                break
            messages.append({"role":"user", "content":message})
            row=run(messages,args.modes[0],args.blocks[0],args.max_tokens,live=True)
            cycles = row.get("summary", {}).get("cycles_completed", 0)
            fallback = row.get("summary", {}).get("fallback_ar", False)
            print(f"\n[{row['decode_tps']:.2f} tok/s; {cycles} speculative cycles; AR fallback={fallback}]",flush=True)
            messages.append({"role":"assistant", "content":row["text"]})
            if args.prompt:
                break
        return
    out=ROOT/args.output
    out.parent.mkdir(parents=True,exist_ok=True)
    rng = random.Random(17)
    for repeat in range(args.repeat):
        jobs = [(mode, block) for mode in args.modes
                for block in ([0] if mode == "baseline" else args.blocks)]
        if args.shuffle:
            rng.shuffle(jobs)
        for mode, block in jobs:
            print(f"Warming {mode} b{block}",flush=True)
            run(PROMPTS[args.prompts[0]],mode,block,32)
            for name in args.prompts:
                row=run(PROMPTS[name],mode,block,args.max_tokens)
                row.update(prompt_name=name,prompt=PROMPTS[name],repeat=repeat,timestamp=time.time())
                with out.open("a") as f:
                    f.write(json.dumps(row)+"\n")
                print(json.dumps({k:v for k,v in row.items() if k not in ("text","token_ids","summary","prompt")}),flush=True)

if __name__=="__main__":
    main()
