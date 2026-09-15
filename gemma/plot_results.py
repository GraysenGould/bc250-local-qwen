#!/usr/bin/env python3
"""Render the results overview from saved measurements and KV layout accounting."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results/gemma'
OUT=RESULTS/'charts'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False})
def result(name):return json.loads((RESULTS/name/'result.json').read_text())
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=160,bbox_inches='tight')
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
    plt.close(fig)

fixed=[result('measured-q8-slots64'),result('measured-q8-slots85')]
warm=[result('dynamic-thermal-v2-baseline'),result('dynamic-thermal-v2-final-probe')]
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,rows,labels,title in [(axes[0],fixed,['6 GiB experts','8 GiB experts'],'Fixed cache · 513 output tokens'),
                            (axes[1],warm,['Initial','After warming'],'Dynamic cache · 512 output tokens')]:
    values=[r['tokens_per_second'] for r in rows]
    bars=ax.bar(labels,values,color=['#286b9a','#dd7c30'],width=.55)
    ax.bar_label(bars,labels=[f'{v:.2f}' for v in values],padding=4)
    ax.set_ylim(0,36);ax.set_ylabel('Decode tokens / second');ax.set_title(title,fontsize=11)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('Gemma 4 decode on M5 Air · 16 GiB RAM · AC power')
save(fig,'decode')

rows=[result('dynamic-thermal-v2-prefill-4k'),result('dynamic-thermal-v2-prefill-16k')]
if (RESULTS/'dynamic-prefill-32k/result.json').exists():
    candidate=result('dynamic-prefill-32k')
    if candidate.get('exit_code') == 0 and 'prefill_s' in candidate:
        rows.append(candidate)
labels=[f"{r['prompt_tokens']:,} tokens" for r in rows]
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,key,title,unit,precision in [(axes[0],'prefill_tokens_per_second','Input processing rate','Input tokens / second',3),
                                  (axes[1],'prefill_s','Time spent in prefill','Seconds',1)]:
    values=[r[key] for r in rows]
    bars=ax.bar(labels,values,color=['#286b9a','#dd7c30'],width=.55)
    ax.bar_label(bars,labels=[f'{v:.{precision}f}' for v in values],padding=4)
    ax.set_ylim(0,max(values)*1.18);ax.set_ylabel(unit);ax.set_title(title,fontsize=11)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('Measured prefill · Q8 KV · dynamic expert cache\nFresh processes; includes lazy expert verification and cache fills',fontsize=12)
save(fig,'prefill')

contexts=[4096,8192,32768,65536,131072,262144]
local=25*1304*8*256
global_width=5*2*512
q8=np.array([(local+n*global_width)*2*68/64/2**30 for n in contexts])
workspace=np.array([2*max(1304*8*256*2,n*2*512*2)/2**30 for n in contexts])
fp16=np.array([(local+n*global_width)*4/2**30 for n in contexts])
x=np.arange(len(contexts))
fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained')
ax.bar(x,q8,label='Stored Q8 K/V',color='#286b9a',width=.58)
ax.bar(x,workspace,bottom=q8,label='Shared FP16 attention workspace',color='#72b6bd',width=.58)
ax.plot(x,fp16,'o--',color='#dd7c30',label='FP16 reference K/V',lw=1.6)
for i,value in enumerate(q8+workspace):
    if i >= 2: ax.text(i,value+.08,f'{value:.2f}',ha='center',fontsize=10)
ax.set_xticks(x,[f'{n//1024}K' for n in contexts]);ax.set_xlabel('Allocated context capacity (tokens)')
ax.set_ylabel('GiB');ax.set_ylim(0,6);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
ax.set_title('Context-memory accounting · excludes weights, experts, and other runtime memory')
ax.legend(loc='upper left')
save(fig,'kv-memory')
(OUT/'kv-memory.json').write_text(json.dumps([{'context_tokens':n,'stored_q8_gib':float(q),'shared_workspace_gib':float(w),'total_context_gib':float(q+w),'fp16_reference_gib':float(f)} for n,q,w,f in zip(contexts,q8,workspace,fp16)],indent=2)+'\n')
