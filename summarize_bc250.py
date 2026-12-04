"""Summarize paired BC-250 runs; enforce the relative HumanEval quality gate."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

def summarize(rows,baseline='ar'):
    grouped=defaultdict(dict)
    for r in rows:
        if 'error' not in r:grouped[r['policy']][(r['task_id'],r.get('repeat',0))]=r
    if baseline not in grouped:raise ValueError('Missing baseline')
    result=[]
    for policy,items in grouped.items():
        keys=items.keys() & grouped[baseline].keys()
        a=[items[k] for k in sorted(keys)];b=[grouped[baseline][k] for k in sorted(keys)]
        if not a:continue
        def rate(rs):
            seconds=sum(r['timings']['predicted_ms']/1000 for r in rs)
            return sum(max(0,r['timings']['predicted_n']-1) for r in rs)/seconds if seconds else 0
        quality=all('scoring' in r for r in a+b)
        passes=sum(r['scoring']['passed'] for r in a) if quality else None
        bp=sum(r['scoring']['passed'] for r in b) if quality else None
        loss=(bp-passes)/bp if quality and bp else None
        result.append(dict(policy=policy,pairs=len(a),passes=passes,baseline_passes=bp,
             decode_tps=rate(a),baseline_decode_tps=rate(b),speedup=rate(a)/rate(b),
             completion_tps=sum(r['tokens'] for r in a)/sum(r['wall_seconds'] for r in a),
             total_seconds=sum(r['wall_seconds'] for r in a),
             relative_score_loss=loss,quality_gate=(passes*10>=bp*9) if quality and bp else None,
             draft_tokens=sum(r['timings'].get('draft_n',0) for r in a),
             accepted_draft_tokens=sum(r['timings'].get('draft_n_accepted',0) for r in a),
             relaxed_acceptance_events=sum(r.get('relaxed_tokens',0) for r in a),
             truncated=sum(r['reached_limit'] for r in a),
             same_output=sum(x['sha256']==y['sha256'] for x,y in zip(a,b))))
    return result

def markdown(result):
    lines=['| Configuration | Matched tasks | Passes | Decode tok/s | vs AR | Completion tok/s | Relative score loss | ≤10% loss |',
           '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in result:
        loss=f"{100*r['relative_score_loss']:.1f}%" if r['relative_score_loss'] is not None else '—'
        gate='PASS' if r['quality_gate'] else 'FAIL' if r['quality_gate'] is False else 'not evaluated'
        lines.append(f"| {r['policy']} | {r['pairs']} | {r['passes'] if r['passes'] is not None else '—'} | "
                     f"{r['decode_tps']:.2f} | {r['speedup']:.2f}× | {r['completion_tps']:.2f} | {loss} | {gate} |")
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',nargs='+');p.add_argument('--baseline',default='ar');p.add_argument('--output')
    args=p.parse_args();rows=[]
    for file in args.input:rows.extend(map(json.loads,Path(file).read_text().splitlines()))
    result=summarize(rows,args.baseline);md=markdown(result);print(md)
    if args.output:
        Path(args.output).write_text(md);Path(args.output).with_suffix('.summary.json').write_text(json.dumps(result,indent=2)+'\n')
