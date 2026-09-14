"""Summarize complete paired lossy HumanEval runs (no token-match quality proxy)."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics as stats


def paired_interval(candidate, reference, repetitions=10000):
    rng = random.Random(420)
    n = len(candidate)
    draws = []
    for _ in range(repetitions):
        indices = rng.choices(range(n), k=n)
        base = sum(reference[i] for i in indices)
        if base:
            draws.append(100 * (sum(candidate[i] for i in indices)/base-1))
    draws.sort()
    return draws[int(len(draws)*0.025)], draws[int(len(draws)*0.975)]


def paired_speed_interval(candidate, reference, repetitions=10000):
    rng = random.Random(421)
    n = len(candidate)
    draws = []
    for _ in range(repetitions):
        indices = rng.choices(range(n),k=n)
        draws.append(sum(reference[i] for i in indices)/sum(candidate[i] for i in indices))
    draws.sort()
    return draws[int(len(draws)*0.025)],draws[int(len(draws)*0.975)]


def summarize(paths, baseline="ar"):
    groups = defaultdict(dict)
    all_rows = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            if row["task_id"] in groups[row["policy"]]:
                raise ValueError(f"Duplicate result: {row['policy']} {row['task_id']}")
            groups[row["policy"]][row["task_id"]] = row
            all_rows.append(row)
    if baseline not in groups:
        raise ValueError("Missing baseline")
    settings = {(r["dataset_sha256"], r["target_revision"], r["draft_revision"],
                 r["max_tokens"], r["block"], r["temperature"],r["thinking"],
                 json.dumps(r["versions"],sort_keys=True)) for r in all_rows}
    if len(settings) != 1:
        raise ValueError("Incompatible experiment settings")
    ids = sorted(set.intersection(*(set(rows) for rows in groups.values())))
    if not ids:
        raise ValueError("No complete paired tasks yet")
    base = [groups[baseline][i] for i in ids]
    base_pass = [r["scoring"]["passed"] for r in base]
    base_time = sum(r["wall_seconds"] for r in base)
    base_decode = sum(r["tokens"] for r in base)/sum(r["tokens"]/r["decode_tps"] for r in base)
    lines = ["# Paired lossy HumanEval results", "",
             f"{len(ids)} tasks complete in every condition; baseline `{baseline}`. "
             f"{len(all_rows)} total rows loaded. Unpaired rows excluded.", "",
             "Custom chat-adapted HumanEval, one greedy completion per task, original tests. "
             "Decode TPS = total tokens / total measured decode time; end-to-end speedup "
             "= baseline total generation wall time / candidate total generation wall time. "
             "Both include failed outputs; tests/warmup/model loading excluded. Natural EOS means "
             "output lengths can differ. Bootstrap intervals are paired, empirical and exploratory.", "",
             "| Policy | Pass / N | Score | Relative score change | 95% paired bootstrap interval | Decode tok/s | Decode speedup | End-to-end speedup | Mean tokens | Lossy tokens |",
             "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    report = {}
    for policy, lookup in groups.items():
        rows = [lookup[i] for i in ids]
        passed = [r["scoring"]["passed"] for r in rows]
        score = sum(passed)/len(ids)
        rel = 100*(sum(passed)/sum(base_pass)-1) if sum(base_pass) else float("nan")
        ci = paired_interval(passed,base_pass)
        throughput = sum(r["tokens"] for r in rows)/sum(r["tokens"]/r["decode_tps"] for r in rows)
        speed = base_time/sum(r["wall_seconds"] for r in rows)
        speed_ci = paired_speed_interval([r["wall_seconds"] for r in rows],
                                         [r["wall_seconds"] for r in base])
        relaxed = sum(r["relaxed_tokens"] for r in rows)
        lines.append(f"| {policy} | {sum(passed)}/{len(ids)} | {score:.2%} | {rel:+.2f}% | "
            f"[{ci[0]:+.2f}%, {ci[1]:+.2f}%] | {throughput:.2f} | {throughput/base_decode:.3f}× | "
            f"{speed:.3f}× | {stats.mean(r['tokens'] for r in rows):.1f} | {relaxed} |")
        regressions = [i for i in ids if groups[baseline][i]["scoring"]["passed"] and not lookup[i]["scoring"]["passed"]]
        fixes = [i for i in ids if not groups[baseline][i]["scoring"]["passed"] and lookup[i]["scoring"]["passed"]]
        report[policy] = dict(n=len(ids),passed=sum(passed),score=score,
            relative_score_change=rel,ci95_relative=ci,decode_tps=throughput,
            e2e_speedup=speed,e2e_speedup_ci95=speed_ci,
            median_decode_tps=stats.median(r["decode_tps"] for r in rows),
            regressions=regressions,fixes=fixes,
            changed_outputs=sum(lookup[i]["sha256"]!=groups[baseline][i]["sha256"] for i in ids),
            truncated=sum(r["reached_limit"] for r in rows),
            peak_gb=max(r["peak_gb"] for r in rows),
            relaxed_tokens=relaxed,total_wall=sum(r["wall_seconds"] for r in rows))
    lines += ["", "## Diagnostics", "", "```json", json.dumps(report,indent=2), "```", "",
              "Score retention on this set is not a guarantee on SWE-bench, longer contexts, "
              "sampling, or unseen workloads. A bootstrap interval on a small/adaptive study "
              "does not establish broad non-inferiority."]
    return "\n".join(lines)+"\n", report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files",nargs="+")
    p.add_argument("--baseline",default="ar")
    p.add_argument("--output")
    args = p.parse_args()
    markdown, report = summarize(args.files,args.baseline)
    if args.output:
        Path(args.output).write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
