#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
# Keep strict verification and the benchmarked Vulkan kernels explicit.
export BC250_LOSSY_GAP=0
export BC250_VK_VECTOR_COLS=8
export GGML_VK_VISIBLE_DEVICES=0
exec .runtime/llama.cpp/build/bin/llama-server \
  -m models/Qwen3.5-9B-Q4_K_M.gguf \
  -md models/qwen35-9b-dflash-Q4_K_M.gguf \
  --alias qwen3.5-9b-dflash-lossless \
  --host 127.0.0.1 --port 8092 --cors-origins localhost \
  -ngl 99 --device Vulkan0 -ngld 99 --device-draft Vulkan0 \
  -c 65536 -np 1 -b 512 -ub 256 -t 6 -fa on --fit off \
  --cache-ram 0 --no-cache-idle-slots --no-context-shift --spec-type draft-dflash \
  --spec-draft-n-max 4 --spec-draft-n-min 1 \
  --temp 0 --repeat-penalty 1 --jinja \
  --reasoning off \
  --metrics
