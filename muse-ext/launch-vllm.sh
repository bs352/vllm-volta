#!/bin/bash
# Muse-Glimmer 1.5 30B on 2x V100 16GB via 1Cat-vLLM v1.6.1 runtime (1CatRT v1.6.1 tag).
# Uses NVFP4 W4A16 text-only checkpoint, native QPN2 layout, FP16 KV cache, no spec.
# Custom kernels come from MUSE_SM70_EXT_DIR (single muse_sm70*.so) through the overlay.
set -e
RUNTIME="${RUNTIME:?set RUNTIME to the 1Cat-vLLM v1.6.1 env dir (contains bin/vllm)}"
MODEL="${MODEL:?set MODEL to the Muse-Glimmer 1.5 30B NVFP4 vLLM text checkpoint dir}"
OVERLAY="${OVERLAY:-$(cd "$(dirname "$0")" && pwd)/overlay}"
EXT_DIR="${MUSE_SM70_EXT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
MODEL_NAME="${MODEL_NAME:-Muse-Glimmer-1.5-30B}"
PORT="${PORT:-8000}"
exec env MUSE_VLLM_TEXT_ONLY=1 MUSE_VLLM_NATIVE_QPN2=1 MUSE_QPN2_ALL_ROLES=1 \
  MUSE_SM70_EXT_DIR="$EXT_DIR" \
  PYTHONPATH="$OVERLAY" \
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2}" \
  VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/tmp/muse-vllm-cache}" \
  VLLM_SM70_NVFP4_QPN2=1 VLLM_SM70_NVFP4_QPN2_PREFILL=1 \
  "$RUNTIME/bin/vllm" serve "$MODEL" \
  --served-model-name "$MODEL_NAME" \
  --host 0.0.0.0 --port "$PORT" \
  --tensor-parallel-size 2 --max-model-len "${MAX_MODEL_LEN:-262144}" \
  --gpu-memory-utilization "${UTIL:-0.90}" --kv-cache-dtype float16 \
  --trust-remote-code --language-model-only --reasoning-parser muse "$@"
