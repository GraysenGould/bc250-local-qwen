#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
slots="${QWEN_BATCH_SLOTS:-8}"
[[ "$slots" =~ ^[1-9][0-9]*$ ]] || { echo 'QWEN_BATCH_SLOTS must be a positive integer' >&2; exit 1; }
export GGML_VK_VISIBLE_DEVICES=0 BC250_VK_VECTOR_COLS=8 BC250_LOSSY_GAP=0
exec .runtime/llama.cpp/build/bin/llama-server \
  -m models/Qwen3.5-9B-Q4_K_M.gguf --alias qwen3.5-9b-batched \
  --host 127.0.0.1 --port "${QWEN_PORT:-8093}" \
  -ngl 99 --device Vulkan0 -c "$((slots * 4096))" -np "$slots" \
  --kv-unified-per-slot 4096 -cb -b 512 -ub 256 -t 6 -fa on --fit off \
  --cache-ram 0 --no-cache-idle-slots --no-context-shift --spec-type none \
  --temp 0 --repeat-penalty 1 --jinja --reasoning off --metrics "$@"
