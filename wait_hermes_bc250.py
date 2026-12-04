"""Wait for the exact Hermes model and context to be ready at service startup."""
import json
import time
import urllib.request
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--model', default='qwen3.5-9b-dflash-lossless')
parser.add_argument('--context', type=int, default=65536)
parser.add_argument('--timeout', type=int, default=180)
args = parser.parse_args()
deadline = time.monotonic() + args.timeout
while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen('http://127.0.0.1:8092/props', timeout=2) as r:
            props = json.load(r)
        assert props['model_alias'] == args.model
        assert props['default_generation_settings']['n_ctx'] == args.context
        assert props['total_slots'] == 1
        break
    except (OSError, ValueError, AssertionError, KeyError):
        time.sleep(1)
else:
    raise SystemExit(f'Hermes backend {args.model} was not ready after {args.timeout} seconds')
