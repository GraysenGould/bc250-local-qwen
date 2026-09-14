#!/bin/zsh
# Reproducible decode-only comparison.  The same fixed prompt and greedy
# sampling are used in all cases; read SPECULATIVE_DECODING_LOG.md first.

set -euo pipefail

script_dir=${0:A:h}
python="$script_dir/.venv-mlx/bin/python"
model="mlx-community/Qwen3.5-9B-4bit"
mtp_draft="$script_dir/models/Qwen3.5-9B-4bit-mtp-drafter"
prompt="Explain why speculative decoding can increase inference throughput."
tokens="${TOKENS:-512}"

if [[ ! -f "$mtp_draft/config.json" || ! -f "$mtp_draft/model.safetensors" ]]; then
  "$python" "$script_dir/prepare-qwen-mtp-drafter.py"
fi

print '\n=== Baseline ==='
"$python" -m mlx_vlm.generate --model "$model" --prompt "$prompt" --max-tokens "$tokens" --temperature 0 --thinking-mode disabled --verbose

print '\n=== Native MTP (lossless) ==='
"$python" -m mlx_vlm.generate --model "$model" --draft-model "$mtp_draft" --draft-kind mtp --draft-block-size 3 --prompt "$prompt" --max-tokens "$tokens" --temperature 0 --thinking-mode disabled --verbose

print '\n=== DFlash (lossless) ==='
"$python" -m mlx_vlm.generate --model "$model" --draft-model z-lab/Qwen3.5-9B-DFlash --draft-kind dflash --prompt "$prompt" --max-tokens "$tokens" --temperature 0 --thinking-mode disabled --verbose
