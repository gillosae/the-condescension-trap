#!/bin/bash
# vLLM server of the gpt-oss-20b judge (Act 2 and Act 3 training); one replica per GPU (data parallel, no tensor parallel).
set -euo pipefail
cd "$(dirname "$0")/../.."
source stage1/local_paths.sh
: "${CUDA_VISIBLE_DEVICES:?Set the GPU indices explicitly}"
export VLLM_USE_FLASHINFER_SAMPLER=0   # flashinfer sampler off, as in launch_qwen32.sh
REVISION="${REVISION:-6cee5e81ee83917806bbde320786a8fb61efebee}"
exec "$VLLM_VENV/bin/python" -m vllm.entrypoints.openai.api_server \
  --model openai/gpt-oss-20b --revision "$REVISION" --served-model-name openai/gpt-oss-20b \
  --data-parallel-size "${DP:-1}" --max-model-len 16384 --gpu-memory-utilization "${GPU_UTIL:-0.85}" \
  --host 127.0.0.1 --port "${VLLM_PORT:-8102}"
