#!/usr/bin/env python3
"""Sustained serial prefill/decode load with macmon sensors and a time bound."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('--minutes', type=float, default=2)
p.add_argument('--label', default='dynamic-thermal')
a = p.parse_args()
out = ROOT / 'results/gemma' / a.label
out.mkdir(exist_ok=False)
start = time.monotonic()
runs = []
active = None
with (out / 'sensors.jsonl').open('w') as sensors, (out / 'monitor-stderr.txt').open('w') as monitor_errors:
    monitor = subprocess.Popen(['macmon', 'pipe', '-s', '100000', '-i', '1000'], stdout=sensors, stderr=monitor_errors)
    try:
        cases = [('baseline', None), ('prefill-4k', 4096), ('prefill-16k', 16384),
                 ('prefill-32k', 32768), ('prefill-64k', 65536), ('prefill-128k', 131072),
                 ('prefill-254k', 260096)]
        index = 0
        while time.monotonic() - start < a.minutes * 60:
            name, size = cases[index] if index < len(cases) else (f'steady-{index}', None)
            label = a.label + '-' + name
            remaining = a.minutes * 60 - (time.monotonic() - start)
            command = ['python3', 'gemma/benchmark.py', '--label', label, '--slots', '128',
                       '--dynamic', '--context', '262144', '--max-new', '512', '--timeout', str(remaining)]
            if size:
                command += ['--prompt-file', str(ROOT / f'results/gemma/prefill-prompts/{size}.json')]
            print(f'{time.monotonic()-start:.1f}s starting {label}', flush=True)
            with (out / f'{name}-driver.txt').open('w') as log:
                active = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                code = active.wait()
            active = None
            result_file = ROOT / 'results/gemma' / label / 'result.json'
            result = json.loads(result_file.read_text()) if result_file.exists() else {'exit_code': code}
            runs.append({'label': label, 'elapsed_s': time.monotonic()-start, 'result': result})
            (out / 'runs.json').write_text(json.dumps(runs, indent=2)+'\n')
            if code:
                if result.get('guard_reason') == 'requested time limit reached': break
                raise RuntimeError(f'{label} failed; inspect saved artifacts')
            index += 1
        # A fixed-prompt final probe provides a closer like-for-like thermal
        # comparison than comparing short-context and long-context decode rates.
        label = a.label + '-final-probe'
        with (out / 'final-probe-driver.txt').open('w') as log:
            active = subprocess.Popen(['python3','gemma/benchmark.py','--label',label,'--slots','128',
                '--dynamic','--context','262144','--max-new','512','--timeout','180'],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            code = active.wait()
        active = None
        result_file = ROOT / 'results/gemma' / label / 'result.json'
        if result_file.exists():
            runs.append({'label':label,'elapsed_s':time.monotonic()-start,'result':json.loads(result_file.read_text())})
        (out / 'runs.json').write_text(json.dumps(runs,indent=2)+'\n')
        print(f'{time.monotonic()-start:.1f}s load finished; recording 60 seconds cooldown',flush=True)
        time.sleep(60)
    finally:
        if active is not None and active.poll() is None:
            active.send_signal(signal.SIGINT)
            try: active.wait(timeout=35)
            except subprocess.TimeoutExpired: active.kill(); active.wait()
        monitor.terminate()
        try: monitor.wait(timeout=5)
        except subprocess.TimeoutExpired: monitor.kill(); monitor.wait()
        (out / 'session.json').write_text(json.dumps({'minutes_requested':a.minutes,
            'elapsed_s':time.monotonic()-start,'power':subprocess.check_output(['pmset','-g','batt'],text=True)},indent=2)+'\n')
