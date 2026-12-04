"""Paired quality diagnostics and comparison to the saved Mac subset."""
from collections import defaultdict
import json
from pathlib import Path
from summarize_lossy import paired_interval

ROOT=Path(__file__).resolve().parent

def read(path):return [json.loads(line) for line in path.read_text().splitlines()]

def main():
    rows=read(ROOT/'results/bc250-final.jsonl');groups=defaultdict(dict)
    for r in rows:groups[r['policy']][r['task_id']]=r
    ids=sorted(groups['ar'])
    assert len(ids)==148 and all(set(g)==set(ids) for g in groups.values())
    baseline=[groups['ar'][i]['scoring']['passed'] for i in ids]
    details={}
    for policy,g in groups.items():
        passed=[g[i]['scoring']['passed'] for i in ids]
        details[policy]=dict(passes=sum(passed),tasks=148,
          relative_score_change_ci95=paired_interval(passed,baseline),
          regressions=[i for i in ids if groups['ar'][i]['scoring']['passed'] and not g[i]['scoring']['passed']],
          fixes=[i for i in ids if not groups['ar'][i]['scoring']['passed'] and g[i]['scoring']['passed']],
          changed_outputs=sum(g[i]['sha256']!=groups['ar'][i]['sha256'] for i in ids),
          truncated=sum(g[i]['reached_limit'] for i in ids),
          draft_tokens=sum(g[i]['timings'].get('draft_n',0) for i in ids),
          accepted_draft_tokens=sum(g[i]['timings'].get('draft_n_accepted',0) for i in ids),
          relaxed_acceptance_events=sum(g[i]['relaxed_tokens'] for i in ids))
    (ROOT/'results/bc250-quality-details.json').write_text(json.dumps(details,indent=2)+'\n')
    mac=defaultdict(dict)
    for r in read(ROOT/'results/lossy-final.jsonl'):mac[r['policy']][r['task_id']]=r
    policies={'ar':'ar','strict':'dflash-b4-strict','gap1':'dflash-b4-gap1'}
    shared=set.intersection(*(set(mac[p]) for p in policies),*(set(groups[p]) for p in policies.values()))
    assert len(shared)==46
    lines=['# Matched saved Mac subset versus BC-250','',
           'The same 46 completed tasks from the saved Mac comparison. Different runtimes, '
           'target/draft quantizations, and tuned draft lengths; this is a comparison of the '
           'tested setups, not an isolated hardware comparison. Decode rates use each runtime’s '
           'reported timing convention.','',
           '| Policy | Mac passes / 46 | BC-250 passes / 46 | Mac decode tok/s | BC-250 decode tok/s | BC / Mac |',
           '|---|---:|---:|---:|---:|---:|']
    for old,new in policies.items():
        a=[mac[old][i] for i in shared];b=[groups[new][i] for i in shared]
        arate=sum(r['tokens'] for r in a)/sum(r['tokens']/r['decode_tps'] for r in a)
        brate=sum(r['tokens']-1 for r in b)/sum(r['timings']['predicted_ms']/1000 for r in b)
        lines.append(f"| {old} | {sum(r['scoring']['passed'] for r in a)} | {sum(r['scoring']['passed'] for r in b)} | {arate:.2f} | {brate:.2f} | {brate/arate:.2f}× |")
    (ROOT/'results/bc250-vs-mac.md').write_text('\n'.join(lines)+'\n')
    wr=read(ROOT/'results/bc250-workloads.jsonl');wg=defaultdict(list)
    for r in wr:wg[r['policy'],r['task_id']].append(r)
    lines=['# Repeated workloads by prompt','',
           'Three repetitions per prompt and configuration, 768-token cap, thinking off and greedy. '
           'Decode and completion rates are ratios of totals. Loading and warmup excluded.','',
           '| Policy | Prompt | Decode tok/s | Completion tok/s | Mean request seconds | Truncated / 3 |',
           '|---|---|---:|---:|---:|---:|']
    for (policy,task),rs in sorted(wg.items()):
        decode=sum(r['tokens']-1 for r in rs)/sum(r['timings']['predicted_ms']/1000 for r in rs)
        wall=sum(r['wall_seconds'] for r in rs)
        lines.append(f"| {policy} | {task} | {decode:.2f} | {sum(r['tokens'] for r in rs)/wall:.2f} | {wall/len(rs):.3f} | {sum(r['reached_limit'] for r in rs)} |")
    (ROOT/'results/bc250-workloads-by-prompt.md').write_text('\n'.join(lines)+'\n')
    print('Wrote quality diagnostics, matched Mac comparison and per-prompt workload report.')

if __name__=='__main__':main()
