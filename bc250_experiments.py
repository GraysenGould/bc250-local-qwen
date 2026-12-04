"""Reproducible BC-250/Vulkan throughput and paired HumanEval experiments."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import time
import urllib.request
import urllib.error
from humaneval_sandbox import load_tasks
from bc250_sandbox import score

ROOT = Path(__file__).resolve().parent
BINARY = ROOT / '.runtime/llama.cpp/build/bin/llama-server'
TARGET = ROOT / 'models/Qwen3.5-9B-Q4_K_M.gguf'
DRAFT = ROOT / 'models/qwen35-9b-dflash-Q4_K_M.gguf'
PROMPTS = json.loads((ROOT/'data/bc250-prompts.json').read_text())

def request(path, data=None, timeout=900):
    req = urllib.request.Request('http://127.0.0.1:8091'+path,
            data=json.dumps(data).encode() if data is not None else None,
            headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

class Server:
    def __init__(self, config, logdir):
        self.config=config
        self.logpath=logdir/(config['name']+'.server.log')
    def __enter__(self):
        try:
            with socket.create_connection(('127.0.0.1',8091),timeout=1):
                raise RuntimeError('Port 8091 is already in use; refusing to benchmark another server')
        except (ConnectionRefusedError,TimeoutError):
            pass
        c=self.config
        cmd=[str(BINARY), '-m',str(ROOT/c.get('model',str(TARGET))),
             '-ngl','99','--device','Vulkan0','-c','4096','-np','1',
             '-b','512','-ub',str(c.get('ubatch',256)), '-t',str(c.get('threads',6)),
             '-fa',c.get('flash','on'),'--fit','off','--cache-ram','0',
             '--host','127.0.0.1','--port','8091','--temp','0',
             '--repeat-penalty','1','--spec-type',c.get('spec','none')]
        if c.get('spec','none')!='none':
            cmd+=['--spec-draft-n-max',str(c.get('block',8)),'--spec-draft-n-min','1']
        if c.get('spec')=='draft-dflash':
            cmd+=['-md',str(ROOT/c.get('draft',str(DRAFT))),'-ngld','99','--device-draft','Vulkan0']
        cmd+=c.get('extra',[])
        env=os.environ.copy();env['BC250_LOSSY_GAP']=str(c.get('gap',0));env['GGML_VK_VISIBLE_DEVICES']='0';env['BC250_VK_VECTOR_COLS']='8'
        env.update(c.get('env',{}))
        self.log=self.logpath.open('a');self.log.write(json.dumps({'command':cmd,'config':c})+'\n');self.log.flush()
        self.proc=subprocess.Popen(cmd,stdout=self.log,stderr=subprocess.STDOUT,env=env)
        try:
            deadline=time.monotonic()+600
            while time.monotonic()<deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"Server exited {self.proc.returncode}: {self.logpath}")
                try:
                    if request('/health',timeout=2).get('status')=='ok':return self
                except (OSError, urllib.error.HTTPError):pass
                time.sleep(1)
            raise TimeoutError('Server startup')
        except BaseException:
            self.__exit__()
            raise
    def __exit__(self,*args):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
        self.log.close()
    def generate(self,prompt,limit):
        # Same Qwen thinking-off assistant prefix for every mode; no sampler grammar.
        messages=prompt if isinstance(prompt,list) else [{'role':'user','content':prompt}]
        if any(m['role'] not in ('system','user','assistant') for m in messages):
            raise ValueError('Unsupported chat role')
        formatted=''.join('<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n' for m in messages)
        formatted+='<|im_start|>assistant\n<think>\n\n</think>\n\n'
        logpos=self.logpath.stat().st_size
        start=time.perf_counter()
        r=request('/completion',{'prompt':formatted,'n_predict':limit,'temperature':0,
                  'seed':0,'repeat_penalty':1.0,'cache_prompt':False,'return_tokens':True,
                  'timings_per_token':False})
        elapsed=time.perf_counter()-start
        with self.logpath.open() as f:f.seek(logpos);logs=f.read()
        regrets=[float(line.split('regret=')[1].split()[0]) for line in logs.splitlines() if 'BC250_RELAXED regret=' in line]
        t=r['timings']
        return dict(policy=self.config['name'],config=self.config,prompt=prompt,text=r['content'],
                    tokens=r['tokens_predicted'],token_ids=r.get('tokens',[]),timings=t,
                    decode_tps=t['predicted_per_second'],wall_seconds=elapsed,
                    relaxed_tokens=len(regrets),regret_spent=sum(regrets),max_tokens=limit,
                    reached_limit=r.get('stop_type')=='limit',stop_type=r.get('stop_type'),
                    timestamp=time.time(),temperature=0,thinking=False,
                    sha256=hashlib.sha256(r['content'].encode()).hexdigest())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--configs',required=True)
    p.add_argument('--suite',choices=['workloads','dev','heldout','all'],default='workloads')
    p.add_argument('--count',type=int)
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--max-tokens',type=int,default=512)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    configs=json.loads(Path(args.configs).read_text())
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    logs=out.parent/(out.stem+'-logs');logs.mkdir(exist_ok=True)
    done=set()
    requested={c['name']:c for c in configs}
    if out.exists():
        for r in map(json.loads,out.read_text().splitlines()):
            if r['policy'] in requested and (r['config'] != requested[r['policy']] or
                    r['max_tokens'] != args.max_tokens or r['suite'] != args.suite):
                raise ValueError('Resume settings differ for '+r['policy'])
            if 'error' not in r:done.add((r['policy'],r['task_id'],r['repeat']))
    tasks,digest=load_tasks();random.Random(20260914).shuffle(tasks)
    if args.suite=='workloads': tasks=[dict(task_id=k,prompt=v) for k,v in PROMPTS.items()]
    else:
        tasks=tasks[:16] if args.suite=='dev' else tasks[16:] if args.suite=='heldout' else tasks
        tasks=[t|{'prompt': 'Implement the Python function specified below. Return the complete function '
                   'and any necessary imports inside a single Python code block. Do not include tests '
                   'or explanations.\n\n'+t['prompt'], 'original_task':t} for t in tasks]
    if args.count:tasks=tasks[:args.count]
    # Rotate order between repetitions, loading one model configuration at a time.
    for repeat in range(args.repeat):
        order=configs[repeat%len(configs):]+configs[:repeat%len(configs)]
        for c in order:
            pending=[t for t in tasks if (c['name'],t['task_id'],repeat) not in done]
            if not pending:continue
            print('START',c,flush=True)
            with Server(c,logs) as server:
                server.generate('Write a Python function that adds two integers. Code only.',32)
                for task in pending:
                    row=server.generate(task['prompt'],args.max_tokens)
                    row.update(task_id=task['task_id'],repeat=repeat,suite=args.suite,dataset_sha256=digest)
                    if 'original_task' in task:row['scoring']=score(row['text'],task['original_task'])
                    with out.open('a') as f:f.write(json.dumps(row)+'\n')
                    print(json.dumps({k:row[k] for k in ['policy','task_id','tokens','decode_tps','wall_seconds','relaxed_tokens']} |
                                     {'passed':row.get('scoring',{}).get('passed')}),flush=True)

if __name__=='__main__':main()
