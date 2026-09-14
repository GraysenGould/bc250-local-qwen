#!/bin/zsh
# Experimental lossy greedy decoding. Not distribution- or benchmark-lossless.
set -euo pipefail
script_dir=${0:A:h}
print -u2 "LOSSY DFlash: default target logit gap 1. Experimental; NOT lossless."
exec "$script_dir/.venv-dflash/bin/python" "$script_dir/lossy_benchmark.py" \
  --policies gap1 --chat --max-tokens 2048 "$@"
