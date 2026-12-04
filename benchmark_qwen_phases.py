"""Eight-request prefill/first-token and steady decode measurements, with a RAM guard."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import threading
import time
import urllib.request

from benchmark_qwen_batching import ROOT, command, measure, request

PORT = 8093
BATCH = 8


def memory():
    values = {line.split(':')[0]: int(line.split()[1]) * 1024
              for line in Path('/proc/meminfo').read_text().splitlines()}
    return values['MemAvailable'], values['SwapTotal'] - values['SwapFree']


def stream_batch(prompts):
    barrier = threading.Barrier(BATCH + 1)

    def generate(item):
        slot, prompt = item
        req = urllib.request.Request(f'http://127.0.0.1:{PORT}/completion',
            data=json.dumps(dict(prompt=prompt, id_slot=slot, n_predict=256,
                temperature=0, seed=0, repeat_penalty=1, ignore_eos=True,
                cache_prompt=False, stream=True, return_tokens=True)).encode(),
            headers={'Content-Type': 'application/json'})
        barrier.wait()
        events = []
        final = None
        with urllib.request.urlopen(req, timeout=180) as response:
            for line in response:
                if not line.startswith(b'data: '):
                    continue
                row = json.loads(line[6:])
                now = time.perf_counter()
                if row.get('stop'):
                    final = row
                else:
                    events.extend([now] * len(row.get('tokens', [])))
        if final is None or final['tokens_predicted'] != 256 or len(events) != 256:
            raise RuntimeError(f'Unexpected stream count: {len(events)}, final={final}')
        if final['timings']['cache_n'] != 0 or final['timings']['prompt_n'] != 512:
            raise RuntimeError('Prompt length or cache reuse differs from protocol')
        return dict(slot=slot, token_times=events, timings=final['timings'])

    with ThreadPoolExecutor(max_workers=BATCH) as pool:
        futures = [pool.submit(generate, item) for item in enumerate(prompts)]
        start = time.perf_counter()
        barrier.wait()
        rows = [future.result() for future in futures]
        elapsed = time.perf_counter() - start
    # After the last first token, no prompt work remains. End before any slot stops.
    begin = max(row['token_times'][0] for row in rows)
    end = min(row['token_times'][-1] for row in rows)
    counts = [sum(begin < stamp <= end for stamp in row['token_times']) for row in rows]
    if end - begin < 2:
        raise RuntimeError('Insufficient shared decode interval')
    for row in rows:
        row['token_times'] = [stamp - start for stamp in row['token_times']]
    return dict(wall_seconds=elapsed, output_tokens_per_second=len(prompts) * 256 / elapsed,
                decode_window_start_seconds=begin - start,
                decode_window_end_seconds=end - start,
                decode_window_seconds=end - begin,
                decode_window_tokens=sum(counts), decode_tokens_by_slot=counts,
                aggregate_decode_tokens_per_second=sum(counts) / (end - begin), requests=rows)


def main():
    out = ROOT / 'results' / ('qwen-batch8-phases-' + time.strftime('%Y%m%d-%H%M%S'))
    out.mkdir()
    available, swap_start = memory()
    if available < 10 * 1024**3:
        raise RuntimeError('Need at least 10 GiB available RAM before loading')
    if subprocess.run(['pgrep', '-x', 'llama-server'], capture_output=True).returncode == 0:
        raise RuntimeError('Another llama-server is running')
    cmd = command(BATCH, PORT)
    (out / 'settings.json').write_text(json.dumps(dict(command=cmd, batch=BATCH,
        context_per_slot=4096, prompt_tokens=512, output_tokens=256, repeats=3,
        memory_floor_gib=2, max_swap_growth_mib=256), indent=2) + '\n')
    stop = threading.Event()
    samples = []
    guard_failures = []
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    print(f'OUTPUT {out}', flush=True)
    with (out / 'server.log').open('w') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
            env=os.environ | {'GGML_VK_VISIBLE_DEVICES': '0', 'BC250_VK_VECTOR_COLS': '8', 'BC250_LOSSY_GAP': '0'})

        def guard():
            while not stop.wait(0.5):
                available, swap = memory()
                samples.append(dict(time=time.time(), available_bytes=available, swap_used_bytes=swap))
                if available < 2 * 1024**3 or swap - swap_start > 256 * 1024**2:
                    guard_failures.append(samples[-1])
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
                    raise RuntimeError(f'Server stopped; memory_guard={guard_failures}')
                try:
                    if request(PORT, '/health')['status'] == 'ok':
                        break
                except OSError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError('Startup')
                time.sleep(1)
            slots = request(PORT, '/slots')
            assert len(slots) == BATCH and all(s['n_ctx'] == 4096 for s in slots)
            prompts = []
            suffix = request(PORT, '/tokenize', {'content': '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'})['tokens']
            for slot in range(BATCH):
                text = (f'<|im_start|>user\nRequest {slot}: Explain database indexing in detail. '
                        + 'Discuss lookup costs, storage, updates, and query planning. ' * 500)
                tokens = request(PORT, '/tokenize', {'content': text})['tokens']
                prompts.append(tokens[:512 - len(suffix)] + suffix)
            measure(PORT, prompts, 32)
            results = []
            for repeat in range(3):
                prefill = measure(PORT, prompts, 1)
                assert all(r['timings']['cache_n'] == 0 and r['timings']['prompt_n'] == 512
                           for r in prefill['requests'])
                prefill['aggregate_input_tokens_per_second'] = 4096 / prefill['wall_seconds']
                print(f"repeat={repeat+1} prefill_and_first_token={prefill['aggregate_input_tokens_per_second']:.2f} input tok/s", flush=True)
                decode = stream_batch(prompts)
                row = dict(repeat=repeat + 1, prefill=prefill, decode=decode)
                results.append(row)
                with (out / 'runs.jsonl').open('a') as f:
                    f.write(json.dumps(row) + '\n')
                print(f"repeat={repeat+1} decode={decode['aggregate_decode_tokens_per_second']:.2f} output tok/s, window={decode['decode_window_seconds']:.2f}s", flush=True)
            summary = dict(
                median_prefill_input_tokens_per_second=statistics.median(r['prefill']['aggregate_input_tokens_per_second'] for r in results),
                median_prefill_and_first_token_seconds=statistics.median(r['prefill']['wall_seconds'] for r in results),
                median_aggregate_decode_tokens_per_second=statistics.median(r['decode']['aggregate_decode_tokens_per_second'] for r in results),
                median_end_to_end_output_tokens_per_second=statistics.median(r['decode']['output_tokens_per_second'] for r in results))
            (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
            print(json.dumps(summary), flush=True)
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
            (out / 'memory.json').write_text(json.dumps(dict(samples=samples, guard_failures=guard_failures)) + '\n')
            print('Benchmark server stopped.', flush=True)


if __name__ == '__main__':
    main()
