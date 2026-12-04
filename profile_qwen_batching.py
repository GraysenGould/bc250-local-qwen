"""Compare uninstrumented decode with Vulkan per-operation timestamp profiles."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

import benchmark_qwen_phases as phases
from benchmark_qwen_batching import ROOT, command, measure, request

CASES = {
    'b1-control': (1, False, 8), 'b8-control': (8, False, 8),
    'b1-profile': (1, True, 8), 'b8-profile': (8, True, 8),
    'b8-matrix-control': (8, False, 1), 'b8-matrix-profile': (8, True, 1),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=CASES,
                        default=['b1-control', 'b8-control', 'b1-profile', 'b8-profile'])
    args = parser.parse_args()
    out = ROOT / 'results' / ('qwen-kernel-profile-' + time.strftime('%Y%m%d-%H%M%S'))
    out.mkdir()
    print(f'OUTPUT {out}', flush=True)
    if subprocess.run(['pgrep', '-x', 'llama-server'], capture_output=True).returncode == 0:
        raise RuntimeError('Another server is running')
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    results = []
    for case in args.cases:
        batch, profile, vector_cols = CASES[case]
        available, swap_start = phases.memory()
        if available < 10 * 1024**3:
            raise RuntimeError('Less than 10 GiB available before model load')
        phases.BATCH = batch
        cmd = command(batch, phases.PORT)
        env = os.environ | {'GGML_VK_VISIBLE_DEVICES': '0', 'BC250_VK_VECTOR_COLS': str(vector_cols),
                            'BC250_LOSSY_GAP': '0'}
        for key in ['GGML_VK_PERF_LOGGER', 'GGML_VK_PERF_LOGGER_CONCURRENT']:
            env.pop(key, None)
        if profile:
            env.update(GGML_VK_PERF_LOGGER='1', GGML_VK_PERF_LOGGER_FREQUENCY='1')
        logpath = out / (case + '.log')
        stop = threading.Event()
        samples, failures = [], []
        print(f'START {case}', flush=True)
        with logpath.open('w') as log:
            log.write(json.dumps(dict(command=cmd, profile=profile, vector_cols=vector_cols)) + '\n')
            log.flush()
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)

            def guard():
                while not stop.wait(0.5):
                    available, swap = phases.memory()
                    samples.append(dict(time=time.time(), available_bytes=available, swap_used_bytes=swap))
                    if available < 2 * 1024**3 or swap - swap_start > 256 * 1024**2:
                        failures.append(samples[-1])
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        return

            watcher = threading.Thread(target=guard, daemon=True)
            watcher.start()
            try:
                deadline = time.monotonic() + 180
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError(f'Server exited; guard failures={failures}')
                    try:
                        if request(phases.PORT, '/health')['status'] == 'ok':
                            break
                    except OSError:
                        pass
                    if time.monotonic() > deadline:
                        raise TimeoutError('Startup')
                    time.sleep(1)
                slots = request(phases.PORT, '/slots')
                assert len(slots) == batch and all(s['n_ctx'] == 4096 for s in slots)
                suffix = request(phases.PORT, '/tokenize', {'content':
                    '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'})['tokens']
                prompts = []
                for slot in range(batch):
                    text = (f'<|im_start|>user\nRequest {slot}: Explain database indexing in detail. '
                            + 'Discuss lookup costs, storage, updates, and query planning. ' * 500)
                    tokens = request(phases.PORT, '/tokenize', {'content': text})['tokens']
                    prompts.append(tokens[:512-len(suffix)] + suffix)
                measure(phases.PORT, prompts, 32)
                before = logpath.stat().st_size
                row = phases.stream_batch(prompts)
                after = logpath.stat().st_size
                row.update(case=case, batch=batch, profile=profile, vector_cols=vector_cols,
                           measured_log_start=before, measured_log_end=after, command=cmd)
                results.append(row)
                (out / (case + '.json')).write_text(json.dumps(row, indent=2) + '\n')
                print(f"RESULT {case}: {row['aggregate_decode_tokens_per_second']:.2f} decode tok/s; {row['output_tokens_per_second']:.2f} end-to-end", flush=True)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                stop.set()
                watcher.join(timeout=6)
                (out / (case + '.memory.json')).write_text(json.dumps(dict(samples=samples, failures=failures)) + '\n')
        print(f'STOPPED {case}', flush=True)
    summary = [{k: row[k] for k in ['case', 'batch', 'profile', 'vector_cols',
               'aggregate_decode_tokens_per_second', 'output_tokens_per_second', 'wall_seconds']}
               for row in results]
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
