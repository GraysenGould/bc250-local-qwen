#!/bin/zsh
# Starts an interactive, local MLX chat with Qwen3.5-9B.
# Use Ctrl-D to exit. This does not start a background service.

set -euo pipefail

script_dir=${0:A:h}
exec "$script_dir/.venv-mlx/bin/python" -m mlx_vlm.generate \
  --model mlx-community/Qwen3.5-9B-4bit \
  --chat \
  --thinking-mode disabled \
  "$@"
