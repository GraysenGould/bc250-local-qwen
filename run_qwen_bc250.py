"""Run the benchmark-selected BC-250 model, with greedy thinking-off chat."""
import argparse
import json
from pathlib import Path
import sys
import signal
from bc250_experiments import ROOT, Server

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('prompt',nargs='?')
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--strict',action='store_true',help='Use strict DFlash verification')
    modes.add_argument('--baseline',action='store_true',help='Disable speculation')
    modes.add_argument('--gap',type=int,choices=[1,2],help='Choose a validated lossy gap explicitly')
    p.add_argument('--max-tokens',type=int,default=512)
    args=p.parse_args()
    audit=json.loads((ROOT/'results/bc250-audit.json').read_text())
    name='ar' if args.baseline else 'dflash-b4-strict' if args.strict else f'dflash-b4-gap{args.gap}' if args.gap else audit['fastest_qualifying_lossy']
    if 'gap' in name and name not in audit['qualifying_lossy']:
        raise RuntimeError('Requested lossy mode did not meet the quality gate')
    configs=json.loads((ROOT/'configs/bc250-final.json').read_text())
    config=next(c for c in configs if c['name']==name)
    logs=ROOT/'.runtime/live-logs';logs.mkdir(exist_ok=True)
    messages=[]
    print(f"Loading {name}; greedy, thinking off. /clear resets chat; /exit exits.",file=sys.stderr)
    def terminate(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,terminate)
    try:
        with Server(config,logs) as server:
            while True:
                try:prompt=args.prompt if args.prompt is not None else input('You: ')
                except EOFError:break
                if prompt=='/exit':break
                if prompt=='/clear':
                    messages=[]
                    if args.prompt is not None:break
                    continue
                messages.append(dict(role='user',content=prompt))
                row=server.generate(messages,args.max_tokens)
                print(row['text'],flush=True)
                print(f"[{row['decode_tps']:.2f} decode tok/s; {row['tokens']} tokens; {row['wall_seconds']:.2f}s total]",file=sys.stderr)
                messages.append(dict(role='assistant',content=row['text']))
                if args.prompt is not None:break
    except KeyboardInterrupt:
        pass

if __name__=='__main__':main()
