#!/bin/zsh
# Greedy target-verified decoding; only the MTP drafter is quantized/trimmed.
set -euo pipefail
script_dir=${0:A:h}
python="$script_dir/.venv-mlx/bin/python"
"$python" "$script_dir/prepare-qwen-mtp-drafter.py" --q-bits 4
exec "$python" "$script_dir/qwen_experiments.py" \
  --configs "${QWEN_CONFIG:-mtp-q4-b2-v32768}" \
  --chat --max-tokens 2048 "$@"
