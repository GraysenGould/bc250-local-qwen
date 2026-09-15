#!/usr/bin/env python3
"""Summarize saved thermal/prefill evidence and render an exportable chart."""
import argparse
import json
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('label');p.add_argument('--plot',action='store_true');a=p.parse_args()
folder=ROOT/'results/gemma'/a.label
rows=[json.loads(x) for x in (folder/'sensors.jsonl').read_text().splitlines() if x.strip()]
runs=json.loads((folder/'runs.json').read_text()) if (folder/'runs.json').exists() else []
summary={'sensor_samples':len(rows),'cpu_temp_max_c':max(x['temp']['cpu_temp_avg'] for x in rows),
         'gpu_temp_max_c':max(x['temp']['gpu_temp_avg'] for x in rows),
         'initial_temperatures_c':rows[0]['temp'],'final_temperatures_c':rows[-1]['temp'],
         'swap_initial_gib':rows[0]['memory']['swap_usage']/2**30,
         'swap_peak_gib':max(x['memory']['swap_usage'] for x in rows)/2**30,
         'gpu_mhz_median':statistics.median(x['gpu_freq_mhz'] for x in rows),
         'stages':[]}
text=['# Dynamic Gemma: prefill and sustained thermal test','','## Measurements','',
'| Stage | Input tokens | Prefill seconds | Prefill tokens/s | TTFT seconds | Decode tokens/s | Peak private footprint GiB |',
'| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for row in runs:
    d=row['result'];name=row['label'];err=ROOT/'results/gemma'/name/'stderr.txt'
    events=err.read_text() if err.exists() else ''
    slots=[int(m) for m in re.findall(r'\[cache-resize\].*? to=(\d+)',events)]
    stage={'label':name,'exit_code':d.get('exit_code'),'guard_reason':d.get('guard_reason'),
           'minimum_expert_slots':min(slots,default=None),'maximum_expert_slots':max(slots,default=None)}
    if 'prefill_s' in d:
        stage.update({k:d[k] for k in ['prompt_tokens','prefill_s','prefill_tokens_per_second','time_to_first_token_s','tokens_per_second','peak_sampled_footprint_bytes']})
        text.append(f"| [{name.replace(a.label+'-','')}]({('../'+name+'/result.json')}) | {d['prompt_tokens']:,} | {d['prefill_s']:.2f} | {d['prefill_tokens_per_second']:.2f} | {d['time_to_first_token_s']:.2f} | {d['tokens_per_second']:.2f} | {d['peak_sampled_footprint_bytes']/2**30:.2f} |")
    else:
        progress=re.findall(r'\[prefill-progress\] tokens=(\d+) total=(\d+) elapsed_s=([\d.]+)',events)
        if progress:
            done,total,elapsed=progress[-1];stage.update(processed_input_tokens=int(done),requested_input_tokens=int(total),elapsed_prefill_s=float(elapsed))
            text.append(f'| {name.replace(a.label+"-","")} — interrupted | {int(done):,} / {int(total):,} | ≥{float(elapsed):.2f} | partial only | — | — | {d.get("peak_sampled_footprint_bytes",0)/2**30:.2f} |')
    summary['stages'].append(stage)
text+=['','Prefill includes lazy expert-file verification and cache fills in each fresh process. TTFT includes tokenizer/runtime setup. Decode token limits are deliberate for these load probes; truncated answers are not quality-benchmark results. Peak private footprint excludes clean mapped common weights. Context capacity was 262,144, Q8 KV, dynamic expert cache with a 128-slot ceiling, 128-token prefill chunks, and the automatic runtime budget.','',
'## Thermal observations','',f"- Maximum sampled average CPU temperature: **{summary['cpu_temp_max_c']:.1f}°C**; GPU: **{summary['gpu_temp_max_c']:.1f}°C**.",
f"- Swap: {summary['swap_initial_gib']:.2f} GiB at start; {summary['swap_peak_gib']:.2f} GiB peak.",
'- These are macmon average sensors, not the hottest individual core. The machine is fanless. Input length, expert routing, page-cache state, and thermal conditions all affect speed.','',
'Full-context allocation and GPU attention were separately tested at all 262,144 positions. That synthetic test is not a real 256K prompt or a long-context quality evaluation. The table above states the actual prompt-processing limits reached during this bounded test.','',
'Raw evidence: [sensors](sensors.jsonl), [run metadata](runs.json), [session](session.json).','']
if runs and (folder/'session.json').exists():
    session=json.loads((folder/'session.json').read_text())
    text += ['## Duration and interpretation', '',
             f"Recorded {session['elapsed_s']/60:.2f} minutes including setup, prompt probes, final decode, and cooldown. The original 30-minute request was shortened when the user clarified that only a couple of minutes of warmup was wanted; the machine was already warm, so the active 16K case was completed and the remaining ladder was stopped.", '',
             'The 32K launch was cancelled before a completed measurement. The separate `dynamic-thermal` folder is an early controller-tuning attempt and is excluded.', '']
    first,last=runs[0]['result'],runs[-1]['result']
    if 'tokens_per_second' in first and 'tokens_per_second' in last:
        drop=100*(1-last['tokens_per_second']/first['tokens_per_second'])
        summary['warm_decode_drop_percent']=drop
        text += [f"The identical short prompt/output slowed from **{first['tokens_per_second']:.3f} to {last['tokens_per_second']:.3f} decode tokens/s ({drop:.1f}%)**. Both held 99 expert slots throughout. The GPU clock dropped from the early burst and settled around 1.1–1.2 GHz during the long prefill. This is consistent with sustained thermal/power limits; page-cache and workload history were not independently controlled.", '',
                 '## Why a full-context prompt can take over an hour', '',
                 'The 16K probe averaged 49.055 input tokens/s. At that constant rate, 262,144 tokens would take about **89 minutes** before the answer starts. The five global-attention layers attend over growing histories, so their aggregate prompt work grows roughly quadratically with length. The local-attention layers keep bounded windows. Shrinking expert capacity can increase SSD misses, and the current Q8 implementation dequantizes stored history for the existing attention kernels. Memory fit therefore does not imply low latency.', '',
                 'The full real-prompt validation was declined by the user. **16,358 input tokens is the largest completed real input here.** Full-size KV allocation and attention were tested synthetically, with 39 focused tests passing.', '',
                 '![Temperature, clock, and memory trace](thermals.png)', '', '[Download chart PDF](thermals.pdf)', '']
(folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(folder/'README.md').write_text('\n'.join(text))
if a.plot:
    import datetime
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t0=datetime.datetime.fromisoformat(rows[0]['timestamp'])
    ts=[(datetime.datetime.fromisoformat(x['timestamp'])-t0).total_seconds()/60 for x in rows]
    fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True,layout='constrained')
    for key,label in [('cpu_temp_avg','CPU'),('gpu_temp_avg','GPU')]:axes[0].plot(ts,[x['temp'][key] for x in rows],label=label,lw=1)
    axes[0].set_ylabel('Average sensor °C');axes[0].legend(loc='lower right')
    axes[1].plot(ts,[x['gpu_freq_mhz'] for x in rows],color='#5b45a6',lw=1);axes[1].set_ylabel('GPU MHz')
    axes[2].plot(ts,[x['memory']['ram_usage']/2**30 for x in rows],label='System RAM',lw=1)
    axes[2].plot(ts,[x['memory']['swap_usage']/2**30 for x in rows],label='Swap',lw=1);axes[2].set_ylabel('GiB');axes[2].legend(loc='best');axes[2].set_xlabel('Elapsed minutes')
    for ax in axes:
        ax.grid(alpha=.2)
        for run in runs: ax.axvline(run['elapsed_s']/60,color='black',alpha=.15,lw=.7)
    fig.suptitle('Gemma 4 on M5 Air · dynamic expert cache · AC power\nPrefill ladder, final decode probe, and cooldown',fontsize=13)
    fig.savefig(folder/'thermals.png',dpi=160)
    fig.savefig(folder/'thermals.pdf')
print(json.dumps(summary,indent=2))
