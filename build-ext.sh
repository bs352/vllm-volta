#!/usr/bin/env bash
# Build gguf_skinny_sm70 for SM70 (V100) in ext/.
# Requires a CUDA toolkit and CUDA-enabled torch matching the target engine
# runtime (Python 3.12, torch 2.10.0+cu128, CUDA 12.8 for 1Cat-vLLM v1.6.1).
set -euo pipefail
cd "$(dirname "$0")/ext"
export TORCH_CUDA_ARCH_LIST=7.0
exec python3 setup.py build_ext --inplace
