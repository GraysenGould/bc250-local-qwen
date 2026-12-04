#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec python3 run_qwen_bc250.py "$@"
