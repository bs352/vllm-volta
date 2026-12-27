#!/usr/bin/env bash
# Qwen4-35B-A3B IQ3_XXS (GGUF) launch profile.
# Same engine/patches as launch.sh, plus IQ3 lattice decode/prefill kernels:
#   ext v0.20.0 + patches 05 06 07 08 10 12 13 15 17 18 19 20 21 22
#
# Required environment: same as launch.sh, with IQ3_MODEL instead of MODEL.
# Optional: IQ3_CACHE_ROOT (default: $HOME/.cache/qwen4-vllm-iq3).
set -euo pipefail

: "${IQ3_MODEL:?set IQ3_MODEL to the first Qwen4-35B-A3B-UD-IQ3_XXS shard}"

HERE=$(cd "$(dirname "$0")" && pwd)
export MODEL="$IQ3_MODEL"
export CACHE_ROOT="${IQ3_CACHE_ROOT:-$HOME/.cache/qwen4-vllm-iq3}"
exec "$HERE/launch.sh"
