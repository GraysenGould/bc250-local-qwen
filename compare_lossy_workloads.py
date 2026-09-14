"""Matched natural-EOS comparison on our previous prose/code/JSON prompts."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import time

from dflash_experiments import PROMPTS
from lossy_benchmark import load_bundle, generate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policies",nargs="+",default=["ar","strict","gap1"])
    p.add_argument("--repeat",type=int,default=3)
    p.add_argument("--max-tokens",type=int,default=768)
    p.add_argument("--output",default="results/lossy-workloads.jsonl")
    args = p.parse_args()
    path = Path(args.output)
    bundle = load_bundle()
    for policy in args.policies:
        generate(bundle,PROMPTS["code"],policy,32)
    rng = random.Random(914)
    thermal = path.with_suffix(".thermal.jsonl").open("x")
    monitor = subprocess.Popen(["macmon","pipe","-s","2000","-i","1000"],
                               stdout=thermal,stderr=subprocess.DEVNULL)
    try:
        with path.open("x") as handle:
            for repeat in range(args.repeat):
                for name,prompt in PROMPTS.items():
                    policies = list(args.policies)
                    rng.shuffle(policies)
                    for policy in policies:
                        timestamp = time.time()
                        row = generate(bundle,prompt,policy,args.max_tokens)
                        row.update(prompt_name=name,prompt=prompt,repeat=repeat,timestamp=timestamp)
                        handle.write(json.dumps(row)+"\n")
                        handle.flush()
                        print(json.dumps({k:row[k] for k in ("policy","prompt_name","repeat","decode_tps",
                            "wall_seconds","tokens","relaxed_tokens")}),flush=True)
    finally:
        monitor.terminate()
        monitor.wait(timeout=5)
        thermal.close()


if __name__ == "__main__":
    main()
