"""Summarize repeated measurements and run small local correctness probes.

These probes are not SWE-bench. Generated code is limited to the requested
function and executed in a subprocess with a timeout and restricted builtins.
"""
import argparse
import ast
from collections import defaultdict
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys


def normalized_ids(row):
    ids = row["token_ids"][:row["tokens"]]
    # Qwen's im_end token. Some early DFlash runs recorded a committed tail
    # after EOS; that is not part of the model's answer.
    if 248046 in ids:
        ids = ids[:ids.index(248046) + 1]
    return ids


def normalized_tps(row):
    return row["decode_tps"] * len(normalized_ids(row)) / row["tokens"]


def score(row):
    # The alternative runner initially decoded the stop marker as visible text.
    # EOS is a control token, not part of the JSON answer.
    text = row["text"].strip().removesuffix("<|im_end|>").strip()
    if row["prompt_name"] == "json":
        try:
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
            value = json.loads(cleaned)
            ok = value == {"primes": [2,3,5,7,11,13,17,19,23,29],
                           "squares": [x*x for x in range(1,11)], "gcd": 6}
            return "PASS" if ok else "FAIL"
        except Exception:
            return "FAIL: invalid JSON"
    if row["prompt_name"] != "code":
        return "not scored"
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    source = match.group(1) if match else text
    try:
        tree = ast.parse(source)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "merge_intervals")
        forbidden = (ast.Import, ast.ImportFrom, ast.ClassDef, ast.Global, ast.Nonlocal)
        for node in ast.walk(fn):
            if isinstance(node, forbidden):
                return "unscored: unsupported code"
            if isinstance(node, ast.Name) and node.id.startswith("__"):
                return "unscored: unsupported name"
            if isinstance(node, ast.Attribute) and node.attr not in ("copy", "append", "sort", "extend"):
                return "unscored: unsupported attribute"
        isolated = ast.unparse(ast.Module(body=[fn], type_ignores=[]))
        harness = '''
import json,sys
source=json.load(sys.stdin)
allowed={k:globals()["__builtins__"].__dict__[k] for k in ("sorted","list","tuple","len","range","min","max","enumerate","zip","isinstance","int","float","set","reversed")}
ns={"__builtins__":allowed}
exec(source,ns)
fn=ns["merge_intervals"]
cases=[([],[]),([[1,3],[2,6],[8,10],[15,18]],[[1,6],[8,10],[15,18]]),([[1,4],[4,5]],[[1,5]]),([[5,7],[1,3],[2,4]],[[1,4],[5,7]]),([[1,10],[2,3],[4,8]],[[1,10]]),([[-5,-1],[-3,2],[3,3]],[[-5,2],[3,3]]),([[1,1],[1,1]],[[1,1]])]
for inp,want in cases:
    before=[x[:] for x in inp]
    assert fn(inp)==want
    assert inp==before, "mutated input"
print("PASS: 7 cases + non-mutation")
'''
        result = subprocess.run([sys.executable, "-I", "-c", harness], input=json.dumps(isolated),
                                text=True, capture_output=True, timeout=3)
        return result.stdout.strip() if result.returncode == 0 else "FAIL: functional check"
    except (SyntaxError, StopIteration):
        return "unscored: incomplete/invalid code"
    except subprocess.TimeoutExpired:
        return "FAIL: timeout"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--output")
    p.add_argument("--baseline-config", default="baseline")
    args=p.parse_args()
    rows=[json.loads(line) for file in args.files for line in Path(file).read_text().splitlines() if line]
    baselines={}
    for r in rows:
        if r["config"] == args.baseline_config:
            baselines[r["prompt_name"]]=r
    groups=defaultdict(list)
    for row in rows:
        groups[(row["config"],row["prompt_name"])].append(row)
    lines=["# Measured results", "", "Medians of measured runs; per-configuration warmup excluded. Peak memory is MLX allocations, not whole-system RAM.", "",
           "| Configuration | Prompt | Runs | Median tok/s | Peak GB | Exact target token match | Probe |",
           "| --- | --- | ---: | ---: | ---: | --- | --- |"]
    for (config,prompt),rs in groups.items():
        base=baselines.get(prompt)
        # Older screening runner appended a duplicated final event at length
        # stop. Normalize to the reported generation count for comparisons.
        matches=[]
        for r in rs:
            ids=normalized_ids(r)
            matches.append(base is not None and ids == normalized_ids(base))
        quality=sorted(set(score(r) for r in rs))
        lines.append(f"| {config} | {prompt} | {len(rs)} | {statistics.median(normalized_tps(r) for r in rs):.2f} | {max(r['peak_gb'] for r in rs):.2f} | {sum(matches)}/{len(rs)} | {'; '.join(quality)} |")
    text="\n".join(lines)+"\n"
    print(text)
    if args.output:
        Path(args.output).write_text(text)


if __name__=="__main__":
    main()
