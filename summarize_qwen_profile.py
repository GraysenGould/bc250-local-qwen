"""Summarize steady decode Vulkan timestamp blocks, excluding warmup and prefill."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import statistics


def summarize(path):
    row = json.loads(path.read_text())
    text = path.with_suffix('.log').read_bytes()[row['measured_log_start']:row['measured_log_end']].decode()
    blocks = []
    for match in re.finditer(r'Vulkan Timings:\n(.*?)Total time: ([\d.e+]+) us\.', text, re.S):
        body, total = match.groups()
        sizes = re.findall(r'MUL_MAT(?:_VEC)? q4_K m=12288 n=(\d+) k=4096', body)
        if not sizes or any(int(n) != row['batch'] for n in sizes):
            continue
        ops = []
        for name, count, us in re.findall(r'^(.+): (\d+) x [\d.e+]+ us = ([\d.e+]+) us', body, re.M):
            ops.append((name, int(count), float(us)))
        blocks.append((float(total), ops))
    if len(blocks) < 50:
        raise ValueError(f'Too few steady decode graphs: {len(blocks)}')
    # Exclude entry/exit transitions, independently of client timestamp boundaries.
    blocks = blocks[20:-20]
    groups = defaultdict(float)
    details = defaultdict(float)
    for _, ops in blocks:
        for name, _, us in ops:
            if 'MUL_MAT' in name:
                if 'm=248320 ' in name:
                    group = 'vocabulary_projection'
                elif 'm=12288 ' in name or 'k=12288' in name:
                    group = 'feed_forward_weight_matrices'
                else:
                    group = 'other_weight_matrices'
            elif 'GATED_DELTA_NET' in name or 'SSM_CONV' in name:
                group = 'gated_delta_and_convolution'
            elif 'FLASH_ATTN' in name:
                group = 'flash_attention'
            else:
                group = 'other_operations'
            groups[group] += us
            details[name] += us
    n = len(blocks)
    total = sum(t for t, _ in blocks)
    result = dict(case=row['case'], batch=row['batch'], graphs=n,
        mean_gpu_graph_ms=total / n / 1000,
        median_gpu_graph_ms=statistics.median(t for t, _ in blocks) / 1000,
        instrumented_decode_tokens_per_second=row['aggregate_decode_tokens_per_second'],
        groups={k: dict(mean_ms=v/n/1000, percent=100*v/total)
                for k, v in sorted(groups.items(), key=lambda item: -item[1])},
        operations={k: dict(mean_ms=v/n/1000, percent=100*v/total)
                for k, v in sorted(details.items(), key=lambda item: -item[1])})
    path.with_suffix('.breakdown.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'operations'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+', type=Path)
    for path in parser.parse_args().paths:
        summarize(path)
