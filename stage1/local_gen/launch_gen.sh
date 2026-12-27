#!/bin/bash
# Local generator server (vLLM, OpenAI-compatible): stage1/local_gen/launch_gen.sh <model id> <gpu index> <port>
# Optional: REVISION=<commit sha> serves that revision of the weights.
MODEL="${1:?model id}"; GPU="${2:?gpu index}"; PORT="${3:?port}"
cd "$(dirname "$0")/../.."; source hf_env.sh; source stage1/local_paths.sh; . "$VLLM_VENV/bin/activate"
export CUDA_VISIBLE_DEVICES="$GPU" VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}" VLLM_USE_FLASHINFER_SAMPLER=0
exec python -m vllm.entrypoints.openai.api_server --model "$MODEL" --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.85 \
  --host 127.0.0.1 --port "$PORT" --served-model-name "$MODEL" ${REVISION:+--revision "$REVISION"} >> "stage1/local_gen/vllm_${PORT}.log" 2>&1
