#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
runtime="$task_root/.gemma-runtime/.build/release/TurboFieldfareCLI"
model="$task_root/models/gemma4.gturbo"
if [[ ! -x "$runtime" || ! -f "$model/manifest.json" ]]; then
  echo "Gemma runtime or model is missing. See gemma/README.md for setup." >&2
  exit 1
fi
export GEMMA_DYNAMIC_CACHE="${GEMMA_DYNAMIC_CACHE:-1}"
export GEMMA_KV_BITS="${GEMMA_KV_BITS:-8}"
case "$GEMMA_KV_BITS" in
  8|16) ;;
  *) echo "GEMMA_KV_BITS must be 8 or 16." >&2; exit 2 ;;
esac
case "$GEMMA_DYNAMIC_CACHE" in
  1) context_default=262144; slots_default=128 ;;
  0) context_default=32768; slots_default=64 ;;
  *) echo "GEMMA_DYNAMIC_CACHE must be 0 or 1." >&2; exit 2 ;;
esac
if [[ $# == 0 ]]; then
  echo 'Usage: ./run-gemma.sh --chat-prompt "Your prompt" [CLI options]' >&2
  exit 2
fi
exec "$runtime" --model "$model" --max-context "$context_default" \
  --expert-cache-slots "$slots_default" --expert-cache-policy lfu \
  --prefill on --prefill-chunk-tokens 128 --rdadvise off "$@"
