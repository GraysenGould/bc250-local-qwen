"""Measure concurrent Qwen requests on BC-250 with a strict 4096-token slot cap."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parent


def request(port, path, data=None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=None if data is None else json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as response:
        return json.load(response)


def command(slots, port):
    return [str(ROOT / '.runtime/llama.cpp/build/bin/llama-server'),
            '-m', str(ROOT / 'models/Qwen3.5-9B-Q4_K_M.gguf'),
            '--alias', 'qwen3.5-9b-batched', '--host', '127.0.0.1', '--port', str(port),
            '-ngl', '99', '--device', 'Vulkan0', '-c', str(slots * 4096),
            '-np', str(slots), '--kv-unified-per-slot', '4096', '-cb',
            '-b', '512', '-ub', '256', '-t', '6', '-fa', 'on', '--fit', 'off',
            '--cache-ram', '0', '--no-cache-idle-slots', '--no-context-shift',
            '--spec-type', 'none', '--temp', '0', '--repeat-penalty', '1',
            '--jinja', '--reasoning', 'off', '--metrics']


def measure(port, prompts, output_tokens):
    barrier = threading.Barrier(len(prompts) + 1)

    def generate(item):
        slot, prompt = item
        barrier.wait()
        start = time.perf_counter()
        result = request(port, '/completion', {
            'prompt': prompt, 'id_slot': slot, 'n_predict': output_tokens,
            'temperature': 0, 'seed': 0, 'repeat_penalty': 1,
            'ignore_eos': True, 'cache_prompt': False,
        })
        elapsed = time.perf_counter() - start
        if result['tokens_predicted'] != output_tokens or result.get('truncated'):
            raise RuntimeError(f"Invalid completion length: {result}")
        return {'slot': slot, 'tokens': result['tokens_predicted'],
                'prompt_tokens': result['tokens_evaluated'],
                'wall_seconds': elapsed, 'timings': result['timings']}

    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        futures = [pool.submit(generate, item) for item in enumerate(prompts)]
        start = time.perf_counter()
        barrier.wait()
        rows = [future.result() for future in futures]
        elapsed = time.perf_counter() - start
    tokens = sum(row['tokens'] for row in rows)
    return {'wall_seconds': elapsed, 'output_tokens': tokens,
            'output_tokens_per_second': tokens / elapsed,
            'input_plus_output_tokens_per_second':
                (tokens + sum(row['prompt_tokens'] for row in rows)) / elapsed,
            'requests': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batches', nargs='+', type=int, default=[1, 2, 4, 8, 16, 24])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--input-tokens', type=int, default=512)
    parser.add_argument('--output-tokens', type=int, default=256)
    parser.add_argument('--port', type=int, default=8093)
    parser.add_argument('--output', default='results/qwen-batching-4k')
    parser.add_argument('--pause-service', action='store_true')
    parser.add_argument('--leave-service-stopped', action='store_true')
    args = parser.parse_args()
    if args.input_tokens + args.output_tokens > 4096:
        parser.error('Input plus output exceeds the 4096-token context')
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=False)
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', args.port))
    (out / 'settings.json').write_text(json.dumps(vars(args), indent=2) + '\n')
    service = 'qwen-bc250-hermes.service'
    restore = args.pause_service and subprocess.run(
        ['systemctl', '--user', 'is-active', '--quiet', service]).returncode == 0
    if restore:
        if any(slot['is_processing'] for slot in request(8092, '/slots')):
            raise RuntimeError('Live service is busy; refusing to interrupt a request')
        subprocess.run(['systemctl', '--user', 'stop', service], check=True)
    summaries = []
    slow_steps = 0
    proc = None
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        for batch in args.batches:
            cmd = command(batch, args.port)
            print(f'START batch={batch}', flush=True)
            env = os.environ | {'GGML_VK_VISIBLE_DEVICES': '0',
                                'BC250_VK_VECTOR_COLS': '8', 'BC250_LOSSY_GAP': '0'}
            with (out / f'batch-{batch}.server.log').open('w') as log:
                log.write(json.dumps({'command': cmd}) + '\n')
                log.flush()
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
                try:
                    deadline = time.monotonic() + 300
                    while True:
                        if proc.poll() is not None:
                            raise RuntimeError(f'Server exited {proc.returncode}; see batch-{batch}.server.log')
                        try:
                            if request(args.port, '/health')['status'] == 'ok':
                                break
                        except OSError:
                            pass
                        if time.monotonic() > deadline:
                            raise TimeoutError('Server startup')
                        time.sleep(1)
                    slots = request(args.port, '/slots')
                    assert len(slots) == batch and all(s['n_ctx'] == 4096 for s in slots), slots
                    # Exact-length token arrays with request-specific prefixes; cache reuse is disabled.
                    prompts = []
                    for i in range(batch):
                        text = (f'<|im_start|>user\nRequest {i}: Explain database indexing in detail. '
                                + 'Discuss lookup costs, storage, updates, and query planning. ' * 500)
                        tokens = request(args.port, '/tokenize', {'content': text})['tokens']
                        suffix = request(args.port, '/tokenize', {'content':
                            '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'})['tokens']
                        prompts.append(tokens[:args.input_tokens - len(suffix)] + suffix)
                    measure(args.port, prompts, 32)
                    runs = []
                    for repeat in range(args.repeats):
                        row = measure(args.port, prompts, args.output_tokens)
                        row.update(batch=batch, repeat=repeat)
                        with (out / 'runs.jsonl').open('a') as f:
                            f.write(json.dumps(row) + '\n')
                        runs.append(row)
                        print(f"batch={batch} repeat={repeat + 1} output_tok_s={row['output_tokens_per_second']:.2f}", flush=True)
                    rate = statistics.median(r['output_tokens_per_second'] for r in runs)
                    gain = rate / summaries[-1]['median_output_tokens_per_second'] - 1 if summaries else None
                    summary = {'batch': batch, 'context_per_request': 4096,
                               'input_tokens': args.input_tokens, 'output_tokens': args.output_tokens,
                               'median_output_tokens_per_second': rate,
                               'min_output_tokens_per_second': min(r['output_tokens_per_second'] for r in runs),
                               'max_output_tokens_per_second': max(r['output_tokens_per_second'] for r in runs),
                               'gain_over_previous': gain, 'command': cmd}
                    summaries.append(summary)
                    (out / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
                    print('SUMMARY ' + json.dumps(summary), flush=True)
                    slow_steps = slow_steps + 1 if gain is not None and gain < 0.05 else 0
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                    proc = None
            if slow_steps >= 2:
                print('STOP: two successive increases gained less than 5%.', flush=True)
                break
    finally:
        if restore and not args.leave_service_stopped:
            subprocess.run(['systemctl', '--user', 'start', service], check=True)
            print('Restored original Qwen service.', flush=True)


if __name__ == '__main__':
    main()
