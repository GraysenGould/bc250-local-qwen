#!/bin/zsh
# Interactive Qwen3.5-9B chat with its native MTP speculative drafter.
# The MTP drafter is prepared once from published standalone MTP tensors.
# Generation is lossless at temperature 0: every drafted token is verified by
# the 9B target before it is emitted.

set -euo pipefail

script_dir=${0:A:h}
python="$script_dir/.venv-mlx/bin/python"
model="mlx-community/Qwen3.5-9B-4bit"
draft="$script_dir/models/Qwen3.5-9B-4bit-mtp-drafter"

if [[ ! -f "$draft/config.json" || ! -f "$draft/model.safetensors" ]]; then
  "$python" "$script_dir/prepare-qwen-mtp-drafter.py"
fi

exec "$python" "$script_dir/qwen_experiments.py" \
  --configs mtp-bf16-b3 \
  --chat \
  "$@"
