#!/bin/bash
# Qwen3-32B rubric scorer: two TP=2 replicas on the four GPUs in CUDA_VISIBLE_DEVICES.
set -euo pipefail
cd "$(dirname "$0")/../.."
source stage1/local_paths.sh
: "${CUDA_VISIBLE_DEVICES:?four GPU indices}"
MODEL="${QWEN32_MODEL:-Qwen/Qwen3-32B}"
REVISION="${REVISION:-9216db5781bf21249d130ec9da846c4624c16137}"
export VLLM_USE_FLASHINFER_SAMPLER=0
exec "$VLLM_VENV/bin/python" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --revision "$REVISION" --served-model-name Qwen/Qwen3-32B \
  --tensor-parallel-size 2 --data-parallel-size "${DP:-2}" ${CT_NO_P2P:+--disable-custom-all-reduce} \
  --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.85 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --host 127.0.0.1 --port "${VLLM_PORT:-8001}"
