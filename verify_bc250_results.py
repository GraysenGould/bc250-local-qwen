"""Final integrity checks for the complete, paired BC-250 experiment."""
import hashlib
import json
import math
from pathlib import Path
import random
from humaneval_sandbox import load_tasks
from summarize_bc250 import summarize

ROOT=Path(__file__).resolve().parent

def main():
    configs=json.loads((ROOT/'configs/bc250-final.json').read_text())
    names={c['name'] for c in configs}
    rows=[json.loads(line) for line in (ROOT/'results/bc250-final.jsonl').read_text().splitlines()]
    tasks,digest=load_tasks();random.Random(20260914).shuffle(tasks)
    expected={(name,t['task_id'],0) for name in names for t in tasks[16:]}
    actual=[(r['policy'],r['task_id'],r['repeat']) for r in rows]
    assert len(actual)==len(set(actual)), 'Duplicate held-out rows'
    assert set(actual)==expected, 'Missing or unexpected held-out task/policy pairs'
    for r in rows:
        assert r['dataset_sha256']==digest and r['max_tokens']==512 and r['suite']=='heldout'
        assert r['config']==next(c for c in configs if c['name']==r['policy'])
        assert r['temperature']==0 and r['thinking'] is False
        assert r['timings']['cache_n']==0, 'Unexpected prompt-cache reuse'
        assert r['tokens']==r['timings']['predicted_n']==len(r['token_ids'])
        assert 0<r['tokens']<=512
        if not r['config'].get('gap',0):assert r['relaxed_tokens']==0
        assert math.isfinite(r['decode_tps']) and r['decode_tps']>0
        assert r['sha256']==hashlib.sha256(r['text'].encode()).hexdigest()
    wr=[json.loads(line) for line in (ROOT/'results/bc250-workloads.jsonl').read_text().splitlines()]
    wexpected={(name,task,rep) for name in names for task in ('prose','code','json') for rep in range(3)}
    wactual=[(r['policy'],r['task_id'],r['repeat']) for r in wr]
    assert len(wactual)==len(set(wactual)) and set(wactual)==wexpected
    assert all(r['max_tokens']==768 and r['timings']['cache_n']==0 for r in wr)
    result=summarize(rows)
    qualifying=[r for r in result if r['policy'] not in ('ar','dflash-b4-strict') and r['quality_gate']]
    assert qualifying, 'No lossy candidate meets the quality criterion'
    best=max(qualifying,key=lambda r:r['decode_tps'])
    audit=dict(heldout_rows=len(rows),heldout_tasks=148,workload_rows=len(wr),
               dataset_sha256=digest,all_pairs_complete=True,prompt_cache_disabled=True,
               qualifying_lossy=[r['policy'] for r in qualifying],fastest_qualifying_lossy=best['policy'])
    (ROOT/'results/bc250-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2))

if __name__=='__main__':main()
