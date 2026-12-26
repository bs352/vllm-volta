#!/usr/bin/env bash
# Qwen4-35B-A3B IQ4_XS (GGUF) launch profile.
# Engine: 1Cat-vLLM v1.6.1 + gguf_skinny_sm70
# Patches: 05 06 07 08 10 12 13 15 17 18 19
#
# Required environment (see config.env.example):
#   ENGINE_BIN      1Cat-vLLM v1.6.1 env/bin directory (contains ./vllm)
#   SITE_PACKAGES   patched site-packages directory
#   EXT_DIR         directory containing gguf_skinny_sm70*.so
#   MODEL           first shard of Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
#   TOKENIZER       tokenizer directory
#   QWEN4_API_KEY   API key for the served endpoint
#
# Optional:
#   HF_CONFIG_PATH + VISUAL_SAFETENSORS  enable the external vision tower
#   CACHE_ROOT      VLLM_CACHE_ROOT (default: $HOME/.cache/qwen4-1cat)
#   CUDA_VISIBLE_DEVICES (default: 0,1), PORT (8000), MAX_MODEL_LEN (262144)
set -euo pipefail

: "${ENGINE_BIN:?set ENGINE_BIN to the 1Cat-vLLM v1.6.1 env/bin directory}"
: "${SITE_PACKAGES:?set SITE_PACKAGES to the patched site-packages directory}"
: "${EXT_DIR:?set EXT_DIR to the directory containing gguf_skinny_sm70*.so}"
: "${MODEL:?set MODEL to the first GGUF shard}"
: "${TOKENIZER:?set TOKENIZER to the tokenizer directory}"
: "${QWEN4_API_KEY:?set QWEN4_API_KEY}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export VLLM_SM70_FLASHQLA_ORIGINAL_PREFILL=1
export PYTHONPATH="$SITE_PACKAGES"
export VLLM_CACHE_ROOT="${CACHE_ROOT:-$HOME/.cache/qwen4-1cat}"
export GGUF_SKINNY_EXT_DIR="$EXT_DIR"

KVT="{\"kv_connector\":\"SimpleCPUOffloadConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":${CPU_KV_OFFLOAD_BYTES:-25769803776}}}"
SPEC='{"method":"mtp","num_speculative_tokens":4,"draft_sample_method":"greedy","use_local_argmax_reduction":true}'

VISION_ARGS=()
if [[ -n "${HF_CONFIG_PATH:-}" || -n "${VISUAL_SAFETENSORS:-}" ]]; then
  : "${HF_CONFIG_PATH:?set both HF_CONFIG_PATH and VISUAL_SAFETENSORS, or neither}"
  : "${VISUAL_SAFETENSORS:?set both HF_CONFIG_PATH and VISUAL_SAFETENSORS, or neither}"
  VISION_ARGS=(
    --hf-config-path "$HF_CONFIG_PATH"
    --model-loader-extra-config "{\"multimodal_safetensors\":\"$VISUAL_SAFETENSORS\"}"
    --limit-mm-per-prompt '{"image":1}'
    --mm-processor-kwargs '{"max_pixels":1048576}'
  )
fi

cd "$ENGINE_BIN"
exec ./vllm serve "$MODEL" \
  --speculative-config "$SPEC" \
  --served-model-name "${SERVED_MODEL_NAME:-Qwen4-35B-A3B}" \
  --host "${HOST:-0.0.0.0}" --api-key "$QWEN4_API_KEY" \
  --tensor-parallel-size "${TP_SIZE:-2}" \
  --max-model-len "${MAX_MODEL_LEN:-262144}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL:-0.92}" \
  --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-2048}" \
  --mixed-prefill-step-latency-ms 200 --kv-cache-dtype int8 \
  --enable-prefix-caching \
  --kv-transfer-config "$KVT" \
  ${VISION_ARGS[@]+"${VISION_ARGS[@]}"} \
  --tokenizer "$TOKENIZER" \
  --trust-remote-code \
  --mamba-ssm-cache-dtype float32 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml \
  --seed "${SEED:-0}" \
  --port "${PORT:-8000}"
