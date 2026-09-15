#!/usr/bin/env python3
"""Make reproducible technical-context prompts using the installed tokenizer.
Run with .venv-mlx/bin/python (requires Hugging Face tokenizers).
"""
import argparse
import hashlib
import json
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, default=ROOT / 'results/gemma/prefill-prompts')
args = parser.parse_args()
DEST = args.output.resolve()
if DEST.exists() and any(DEST.iterdir()):
    raise SystemExit('Prompt directory already contains saved inputs; choose a new --output directory.')
DEST.mkdir(parents=True, exist_ok=True)
tokenizer = Tokenizer.from_file(str(ROOT / 'models/gemma4.gturbo/tokenizer/tokenizer.json'))
# Capture the currently installed source tree, including local patches.
# Saved prompt files and their hashes are the authoritative benchmark inputs.
source = ROOT / '.gemma-runtime/Sources/TurboFieldfare'
files = sorted(source.rglob('*.swift'))
corpus = '\n\n'.join(f'File: {p.relative_to(source)}\n{p.read_text()}' for p in files)
ids = tokenizer.encode(corpus, add_special_tokens=False).ids
instruction = ('Review the following source archive. Explain the resource constraints, '
               'how attention and expert streaming interact, and two likely implementation risks. '
               'Use only the supplied material. Keep the answer under 200 words.\n\n')
manifest = {'source_sha256': hashlib.sha256(corpus.encode()).hexdigest(), 'cases': []}
for size in [4096, 16384, 32768, 65536, 131072, 260096]:
    # Distinct source files, not a short repeating calibration string. Larger
    # cases cycle the full archive only if necessary; record that explicitly.
    content_ids = (ids * ((size + len(ids) - 1) // len(ids)))[:size-80]
    text = instruction + tokenizer.decode(content_ids, skip_special_tokens=False)
    path = DEST / f'{size}.json'
    path.write_text(json.dumps([{'role': 'user', 'content': text}]) + '\n')
    manifest['cases'].append({'label': size, 'body_tokens': len(tokenizer.encode(text, add_special_tokens=False).ids),
        'source_cycle_count': (size + len(ids) - 1) // len(ids), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
(DEST / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps(manifest, indent=2))
