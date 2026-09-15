#!/usr/bin/env python3
"""Plot within-run prefill progress, expert capacity, and KV allocation."""
import argparse
import json
from pathlib import Path
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('label');a=p.parse_args()
folder=ROOT/'results/gemma'/a.label
text=(folder/'stderr.txt').read_text()
progress=[(int(n),float(t)) for n,_,t in re.findall(r'\[prefill-progress\] tokens=(\d+) total=(\d+) elapsed_s=([\d.]+)',text)]
if not progress:raise SystemExit('No prefill progress recorded')
end=progress[-1][0]
xs=[];rates=[]
for i,(n,t) in enumerate(progress):
    prior_n,prior_t=progress[i-5] if i>=5 else (0,0)
    if t>prior_t:xs.append(n/1024);rates.append((n-prior_n)/(t-prior_t))
cache=[(int(n)/1024,int(b)/2**30) for n,b in re.findall(r'\[cache-resize\] position=(\d+).*? expert_bytes=(\d+)',text) if int(n)<=end]
initial=re.search(r'\[KV\].*? persistent_bytes=(\d+) workspace_bytes=(\d+)',text)
kv=[(0,(int(initial[1])+int(initial[2]))/2**30)] if initial else []
kv += [(int(n)/1024,(int(k)+int(w))/2**30) for n,k,w in re.findall(r'\[KV-grow\] position=(\d+) persistent_bytes=(\d+) workspace_bytes=(\d+)',text) if int(n)<=end]
fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True,layout='constrained')
axes[0].plot(xs,rates,color='#286b9a');axes[0].set_ylabel('Input tokens/s');axes[0].set_ylim(bottom=0)
axes[0].set_title('Trailing prefill rate across up to five progress intervals (~30 seconds)',fontsize=10)
for ax,values,label,color in [(axes[1],cache,'Expert capacity (GiB)','#dd7c30'),(axes[2],kv,'KV + workspace (GiB)','#388b83')]:
    if values:
        values=[*values,(end/1024,values[-1][1])]
        ax.step(*zip(*values),where='post',color=color)
    ax.set_ylabel(label)
for ax in axes:ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
axes[-1].set_xlabel('Input processed (Ki tokens; 1 Ki = 1,024 tokens)')
fig.suptitle(f'Gemma Q8 dynamic cache · {end:,}-token prefill')
fig.savefig(folder/'prefill-progress.png',dpi=160)
fig.savefig(folder/'prefill-progress.pdf')
(folder/'prefill-progress.json').write_text(json.dumps({'progress':progress,'trailing_tokens_per_second':rates,'rate_x_ki_tokens':xs,'expert_capacity_gib':cache,'kv_and_workspace_gib':kv},indent=2)+'\n')

# The sensor stream is machine-wide. Exclude setup and decode using an explicit
# interior window relative to its first timestamp, not process CPU attribution.
sensor_path=ROOT/'results/gemma/prefill-32k-sensors/sensors.jsonl'
if a.label == 'dynamic-prefill-32k' and sensor_path.exists():
    from datetime import datetime
    import statistics
    sensors=[json.loads(line) for line in sensor_path.read_text().splitlines()]
    start=datetime.fromisoformat(sensors[0]['timestamp'])
    elapsed=[(datetime.fromisoformat(row['timestamp'])-start).total_seconds() for row in sensors]
    selected=[row for t,row in zip(elapsed,sensors) if 10 <= t <= 670]
    summary={'scope':'machine-wide, not per-process',
             'window_seconds_from_first_sensor':[10,670],
             'samples':len(selected),
             'mean_cpu_active_percent':100*statistics.mean(row['cpu_active_ratio'] for row in selected),
             'mean_gpu_active_percent':100*statistics.mean(row['gpu_active_ratio'] for row in selected),
             'mean_cpu_power_w':statistics.mean(row['cpu_power'] for row in selected),
             'mean_gpu_power_w':statistics.mean(row['gpu_power'] for row in selected)}
    (folder/'activity-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True,layout='constrained')
    for key,name,color in [('cpu','CPU','#dd7c30'),('gpu','GPU','#286b9a')]:
        axes[0].plot(elapsed,[100*r[key+'_active_ratio'] for r in sensors],label=name,color=color,alpha=.8,linewidth=1)
        axes[1].plot(elapsed,[r[key+'_power'] for r in sensors],label=name,color=color,alpha=.8,linewidth=1)
    axes[0].set_ylabel('Active time (%)');axes[0].set_ylim(0,105);axes[0].legend()
    axes[1].set_ylabel('Reported power (W)');axes[1].set_xlabel('Seconds from first sensor sample')
    for ax in axes:
        ax.axvspan(10,670,color='gray',alpha=.08)
        ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('32K run · machine-wide CPU/GPU activity\nShaded interval supplies the averages; CPU activity is averaged across cores')
    fig.savefig(folder/'cpu-gpu-activity.png',dpi=160)
    fig.savefig(folder/'cpu-gpu-activity.pdf')
