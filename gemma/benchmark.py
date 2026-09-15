#!/usr/bin/env python3
"""Run one Gemma case and preserve output, timing, and native macOS memory samples."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]

# macOS SDK sys/resource.h, struct rusage_info_v4: 16-byte UUID + 35 uint64s.
class RUsage(ctypes.Structure):
    _fields_ = [('uuid', ctypes.c_uint8 * 16), ('values', ctypes.c_uint64 * 35)]


LIBPROC = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)
LIBPROC.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
LIBPROC.proc_pid_rusage.restype = ctypes.c_int


def sample(pid):
    info = RUsage()
    if LIBPROC.proc_pid_rusage(pid, 4, ctypes.byref(info)):
        return None
    v = info.values
    return {'rss_bytes': v[6], 'physical_footprint_bytes': v[7],
            'diskio_read_bytes': v[16], 'diskio_write_bytes': v[17],
            'lifetime_max_footprint_bytes': v[28]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', choices=['short-explanation', 'medium-review', 'long-synthesis'], default='short-explanation')
    parser.add_argument('--slots', type=int, default=64)
    parser.add_argument('--bits', type=int, choices=[8, 16], default=8)
    parser.add_argument('--context', type=int, default=32768)
    parser.add_argument('--max-new', type=int, default=1024)
    parser.add_argument('--label', required=True)
    parser.add_argument('--dynamic', action='store_true')
    parser.add_argument('--memory-gib', type=float)
    parser.add_argument('--prompt-file', type=Path)
    parser.add_argument('--timeout', type=float)
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', args.label):
        parser.error('label must contain only letters, numbers, underscores, and hyphens')
    processes = subprocess.run(['pgrep', '-fl', 'TurboFieldfareCLI|TurboFieldfareServer|TurboFieldfareMac|TurboFieldfareDecodeService|swiftpm-testing-helper|mlx_lm|mlx-lm'], capture_output=True, text=True)
    if processes.returncode == 0:
        raise SystemExit('Another model/test process is running: ' + processes.stdout)
    result = ROOT / 'results/gemma' / args.label
    result.mkdir(parents=True, exist_ok=False)
    prompt = args.prompt_file.resolve() if args.prompt_file else ROOT / 'gemma/prompts' / (args.case + '.json')
    command = [str(ROOT / 'run-gemma.sh'), '--messages-file', str(prompt),
               '--max-context', str(args.context), '--expert-cache-slots', str(args.slots),
               '--max-new', str(args.max_new), '--temperature', '0.2', '--top-k', '64',
               '--top-p', '0.95', '--seed', str({'short-explanation': 20260721,
                                              'medium-review': 20260722,
                                              'long-synthesis': 20260723}[args.case])]
    env = dict(os.environ, GEMMA_KV_BITS=str(args.bits), GEMMA_DYNAMIC_CACHE='1' if args.dynamic else '0')
    if args.memory_gib is not None:
        env['GEMMA_MEMORY_GIB'] = str(args.memory_gib)
    before = subprocess.check_output(['vm_stat'], text=True)
    power = subprocess.check_output(['pmset', '-g', 'batt'], text=True)
    settings = dict(vars(args), prompt_file=str(prompt))
    metadata = dict(settings, command=command, GEMMA_KV_BITS=args.bits,
                    GEMMA_DYNAMIC_CACHE=env['GEMMA_DYNAMIC_CACHE'],
                    GEMMA_MEMORY_GIB=env.get('GEMMA_MEMORY_GIB'),
                    prompt_sha256=hashlib.sha256(prompt.read_bytes()).hexdigest(),
                    power=power, vm_stat_before=before)
    start = time.monotonic()
    samples = []
    guard_reason = None
    with (result / 'stdout.txt').open('w') as output, (result / 'stderr.txt').open('w') as error:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output, stderr=error)
        try:
            while process.poll() is None:
                if args.timeout and time.monotonic() - start >= args.timeout:
                    guard_reason = 'requested time limit reached'
                    process.send_signal(signal.SIGINT)
                    break
                row = sample(process.pid)
                if row:
                    row['elapsed_s'] = time.monotonic() - start
                    samples.append(row)
                    if row['physical_footprint_bytes'] > 11.5 * 2**30:
                        guard_reason = 'process physical footprint exceeded 11.5 GiB'
                        process.send_signal(signal.SIGINT)
                        break
                time.sleep(0.5)
            try:
                code = process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                code = process.wait()
        except BaseException:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
            raise
    text = (result / 'stderr.txt').read_text()
    footer = re.search(r'\[stop=(\w+) prefill=(\d+)tok new=(\d+)tok decode=([\d.]+)s tok/s=([\d.]+)\]', text)
    timing = re.search(r'\[timing\] prefill_tokens=(\d+) prefill_s=([\d.]+) prefill_tok_s=([\d.]+) ttft_s=([\d.-]+) setup_s=([\d.]+)', text)
    if timing:
        metadata.update(prefill_s=float(timing[2]), prefill_tokens_per_second=float(timing[3]),
                        time_to_first_token_s=float(timing[4]), setup_s=float(timing[5]))
    metadata.update(exit_code=code, wall_s=time.monotonic() - start, guard_reason=guard_reason,
                    vm_stat_after=subprocess.check_output(['vm_stat'], text=True),
                    peak_sampled_footprint_bytes=max((x['physical_footprint_bytes'] for x in samples), default=0),
                    lifetime_max_footprint_bytes=max((x['lifetime_max_footprint_bytes'] for x in samples), default=0))
    if footer:
        metadata.update(stop=footer[1], prompt_tokens=int(footer[2]), generated_tokens=int(footer[3]),
                        decode_s=float(footer[4]), tokens_per_second=float(footer[5]), footer=footer[0])
    (result / 'samples.json').write_text(json.dumps(samples, indent=2) + '\n')
    (result / 'result.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2))
    if code or not footer or guard_reason:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
