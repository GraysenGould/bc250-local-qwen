#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/.runtime/toolchain/usr/bin:$PATH"
export LD_LIBRARY_PATH="$PWD/.runtime/toolchain/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CXX="$PWD/.runtime/cxx"
cmake -S .runtime/llama.cpp -B .runtime/llama.cpp/build -G Ninja \
  -DCMAKE_CXX_COMPILER="$PWD/.runtime/cxx" -DCMAKE_PREFIX_PATH="$PWD/.runtime/toolchain/usr" \
  -DGGML_VULKAN=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build .runtime/llama.cpp/build --target llama-server llama-bench llama-quantize -j 6
