"""Report comparable everyday prompts; small probes, not benchmark scores."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

from humaneval_sandbox import score

MERGE_TASK = {
    "entry_point":"merge_intervals",
    "prompt":"def merge_intervals(intervals):\n    pass\n",
    "test":'''def check(candidate):
    cases=[([],[]),([[1,3],[2,6],[8,10],[15,18]],[[1,6],[8,10],[15,18]]),
        ([[1,4],[4,5]],[[1,5]]),([[5,7],[1,3],[2,4]],[[1,4],[5,7]]),
        ([[1,10],[2,3],[4,8]],[[1,10]]),([[-5,-1],[-3,2],[3,3]],[[-5,2],[3,3]]),
        ([[1,1],[1,1]],[[1,1]])]
    for inp,want in cases:
        before=[x[:] for x in inp]
        assert candidate(inp)==want
        assert inp==before, 'mutated input'
''',
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("--output",default="results/lossy-workloads.md")
    args=parser.parse_args()
    rows=list(map(json.loads,Path(args.file).read_text().splitlines()))
    groups=defaultdict(list)
    for row in rows:
        groups[row["prompt_name"],row["policy"]].append(row)
    lines=["# Previous workload prompts: matched lossy comparison","",
           "Three natural-EOS runs per condition; randomized order per prompt/repeat. "
           "These small correctness probes are NOT benchmark scores. Prose is not scored.","",
           "| Prompt | Policy | Runs | Median decode tok/s | Median completion seconds | Median tokens | Probe passes |",
           "|---|---|---:|---:|---:|---:|---|"]
    for (name,policy),batch in groups.items():
        checks=[]
        for row in batch:
            if name=="code":
                checks.append(score(row["text"],MERGE_TASK)["passed"])
            elif name=="json":
                try:
                    checks.append(json.loads(row["text"])==dict(primes=[2,3,5,7,11,13,17,19,23,29],
                        squares=[x*x for x in range(1,11)],gcd=6))
                except ValueError:
                    checks.append(False)
        probe=f"{sum(checks)}/{len(checks)}" if checks else "not scored"
        lines.append(f"| {name} | {policy} | {len(batch)} | "
            f"{statistics.median(r['decode_tps'] for r in batch):.2f} | "
            f"{statistics.median(r['wall_seconds'] for r in batch):.2f} | "
            f"{statistics.median(r['tokens'] for r in batch):.0f} | {probe} |")
    thermal=Path(args.file).with_suffix(".thermal.jsonl")
    if thermal.exists():
        samples=list(map(json.loads,thermal.read_text().splitlines()))
        lines += ["","## Recorded temperatures","",
            "macmon average CPU/GPU sensors; not necessarily hottest individual core.",""]
        for key in ("cpu_temp_avg","gpu_temp_avg"):
            values=[r["temp"][key] for r in samples]
            lines.append(f"- {key}: median {statistics.median(values):.1f}°C, max {max(values):.1f}°C.")
    text="\n".join(lines)+"\n"
    Path(args.output).write_text(text)
    print(text)


if __name__=="__main__":
    main()
