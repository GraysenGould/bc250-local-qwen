#!/bin/zsh
# Faster experimental runtime; target-verified, but not bitwise identical to AR.
set -euo pipefail
script_dir=${0:A:h}
exec "$script_dir/.venv-dflash/bin/python" "$script_dir/dflash_experiments.py" \
  --modes adaptive --blocks 16 --chat --max-tokens 2048 "$@"
