#!/bin/zsh
# Interactive Qwen3.5-9B chat with the matching DFlash speculative drafter.
# DFlash is lossless: the target verifies all proposals before emitting them.
# The first invocation downloads z-lab/Qwen3.5-9B-DFlash into the HF cache.

set -euo pipefail

script_dir=${0:A:h}
exec "$script_dir/.venv-mlx/bin/python" "$script_dir/qwen_experiments.py" \
  --configs dflash-bf16 \
  --chat \
  "$@"
