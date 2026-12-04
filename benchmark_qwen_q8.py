"""Matched Q8_0 phase benchmarks at 1/2/4/8 slots with system and cgroup memory guards."""
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import threading
import time

import benchmark_qwen_phases as phases
from benchmark_qwen_batching import ROOT, command, measure, request


def main():
    model = ROOT / 'models/Qwen3.5-9B-Q8_0.gguf'
    provenance = json.loads((ROOT / 'results/qwen-q8-provenance.json').read_text())
    if not provenance['verified'] or model.stat().st_size != provenance['size_bytes']:
        raise RuntimeError('Missing verified Q8 model')
    if subprocess.run(['pgrep', '-x', 'llama-server'], capture_output=True).returncode == 0:
        raise RuntimeError('Another model server is running')
    out = ROOT / 'results' / ('qwen-q8-batching-' + time.strftime('%Y%m%d-%H%M%S'))
    out.mkdir()
    print(f'OUTPUT {out}', flush=True)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    summaries = []
    for batch in [1, 2, 4, 8]:
        # Reserve a further 0.3 GiB per new slot using the previous observed headroom.
        if summaries and summaries[-1].get('status') == 'complete':
            prev = summaries[-1]
            projected = prev['min_available_gib'] - 0.3 * (batch - prev['batch'])
            if projected < 2.25:
                summaries.append(dict(batch=batch, status='skipped_memory_headroom', projected_available_gib=projected))
                (out / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
                print(f'STOP batch={batch}: projected RAM headroom {projected:.2f} GiB', flush=True)
                break
        available, swap_start = phases.memory()
        if available < 12 * 1024**3:
            raise RuntimeError('Need 12 GiB available before Q8 model load')
        phases.BATCH = batch
        cmd = command(batch, phases.PORT)
        cmd[cmd.index('-m') + 1] = str(model)
        cmd[cmd.index('--alias') + 1] = 'qwen3.5-9b-q8-batched'
        unit = f'qwen-q8-benchmark-{os.getpid()}-{batch}.scope'
        guarded_cmd = ['systemd-run', '--user', '--scope', '--quiet', '--unit', unit,
                       '-p', 'MemoryMax=12G', '-p', 'MemorySwapMax=0', *cmd]
        (out / f'batch-{batch}.settings.json').write_text(json.dumps(dict(command=guarded_cmd,
            context_per_slot=4096, input_tokens=512, output_tokens=256, repeats=3,
            min_available_gib=2, max_swap_growth_mib=128, provenance=provenance), indent=2) + '\n')
        stop = threading.Event()
        samples, failures, results = [], [], []
        print(f'START batch={batch}', flush=True)
        with (out / f'batch-{batch}.server.log').open('w') as log:
            env = os.environ | {'GGML_VK_VISIBLE_DEVICES': '0', 'BC250_VK_VECTOR_COLS': '8', 'BC250_LOSSY_GAP': '0'}
            env.pop('GGML_VK_PERF_LOGGER', None)
            env.pop('GGML_VK_PERF_LOGGER_CONCURRENT', None)
            proc = subprocess.Popen(guarded_cmd, stdout=log, stderr=subprocess.STDOUT, env=env)

            def kill_scope(sig):
                subprocess.run(['systemctl', '--user', 'kill', f'--signal={sig}', unit],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)

            def guard():
                while not stop.wait(0.25):
                    available, swap = phases.memory()
                    samples.append(dict(time=time.time(), available_bytes=available, swap_used_bytes=swap))
                    if available < 2 * 1024**3 or swap - swap_start > 128 * 1024**2:
                        failures.append(samples[-1])
                        kill_scope('SIGKILL')
                        return

            watcher = threading.Thread(target=guard, daemon=True)
            watcher.start()
            error = None
            try:
                deadline = time.monotonic() + 180
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError(f'Server exited {proc.returncode}')
                    try:
                        if request(phases.PORT, '/health')['status'] == 'ok':
                            break
                    except OSError:
                        pass
                    if time.monotonic() > deadline:
                        raise TimeoutError('Server startup')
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
                smoke = request(phases.PORT, '/completion', dict(prompt='The capital of France is',
                    n_predict=16, temperature=0, cache_prompt=False))
                (out / f'batch-{batch}.smoke.json').write_text(json.dumps(smoke, indent=2) + '\n')
                measure(phases.PORT, prompts, 32)
                for repeat in range(3):
                    prefill = measure(phases.PORT, prompts, 1)
                    assert all(r['timings']['prompt_n'] == 512 and r['timings']['cache_n'] == 0
                               for r in prefill['requests'])
                    prefill['input_tokens_per_second'] = batch * 512 / prefill['wall_seconds']
                    decode = phases.stream_batch(prompts)
                    row = dict(batch=batch, repeat=repeat+1, prefill=prefill, decode=decode,
                               combined_tokens_per_second=batch*768/decode['wall_seconds'])
                    results.append(row)
                    with (out / 'runs.jsonl').open('a') as f:
                        f.write(json.dumps(row) + '\n')
                    print(f"batch={batch} repeat={repeat+1} prefill={prefill['input_tokens_per_second']:.2f} decode={decode['aggregate_decode_tokens_per_second']:.2f} combined={row['combined_tokens_per_second']:.2f}", flush=True)
            except Exception as exc:
                error = repr(exc)
                print(f'STOP batch={batch}: {error}; guard={failures}', flush=True)
            finally:
                if proc.poll() is None:
                    kill_scope('SIGTERM')
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        kill_scope('SIGKILL')
                        proc.wait(timeout=10)
                stop.set()
                watcher.join(timeout=12)
                (out / f'batch-{batch}.memory.json').write_text(json.dumps(dict(samples=samples, failures=failures)) + '\n')
            summary = dict(batch=batch, status='complete' if error is None else 'stopped',
                error=error, completed_repeats=len(results),
                min_available_gib=min(s['available_bytes'] for s in samples)/1024**3,
                max_swap_growth_mib=max(0.0, (max(s['swap_used_bytes'] for s in samples)-swap_start)/1024**2))
            if error is None:
                summary.update(
                    prefill_input_tokens_per_second=statistics.median(r['prefill']['input_tokens_per_second'] for r in results),
                    decode_output_tokens_per_second=statistics.median(r['decode']['aggregate_decode_tokens_per_second'] for r in results),
                    combined_tokens_per_second=statistics.median(r['combined_tokens_per_second'] for r in results),
                    end_to_end_output_tokens_per_second=statistics.median(r['decode']['output_tokens_per_second'] for r in results),
                    wall_seconds=statistics.median(r['decode']['wall_seconds'] for r in results))
            summaries.append(summary)
            (out / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
            print('SUMMARY ' + json.dumps(summary), flush=True)
            if error:
                break
    print('Finished; benchmark servers stopped.', flush=True)


if __name__ == '__main__':
    main()
