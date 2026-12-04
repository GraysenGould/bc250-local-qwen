#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export BC250_LOSSY_GAP=0
export BC250_VK_VECTOR_COLS=8
export GGML_VK_VISIBLE_DEVICES=0
# Keep every expert on the BC-250's Vulkan device. CPU expert placement forced
# per-token movement and cut short-prompt decode from 57.1 to 33.1 tok/s.
# Q4 K/V keeps the Hermes-required 64K context within the unified-memory budget.
exec .runtime/llama.cpp/build/bin/llama-server \
  -m models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf \
  --alias gemma-4-26b-a4b \
  --host 127.0.0.1 --port 8092 --cors-origins localhost \
  -ngl 99 --device Vulkan0 --n-cpu-moe 0 \
  --load-mode mmap \
  -c 65536 -np 1 -b 256 -ub 128 -t 6 -fa on --fit off \
  -ctk q4_0 -ctv q4_0 \
  --cache-ram 0 --no-cache-idle-slots --ctx-checkpoints 2 --no-context-shift \
  --temp 0 --repeat-penalty 1 --jinja --reasoning off --metrics
