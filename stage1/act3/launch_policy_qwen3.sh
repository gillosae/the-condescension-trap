#!/bin/bash
# Act 3 policy server for tags g4q / conf: Qwen/Qwen3-8B at the Stage 1 revision with runtime LoRA loading (run_arm.py loads each
# pi_r by name; round 0 is the base model, served as "Qwen/Qwen3-8B"). Runs offline.
#   stage1/act3/launch_policy_qwen3.sh <gpu index or comma list> [port]   (default port 8010)
# Same settings as the Stage 1 generator server (local_gen/launch_gen.sh) except max-model-len 8192 and LoRA, neither of which
# affects sampling; flashinfer sampler off. Another policy of configs/policies.json: set POLICY_MODEL, POLICY_REVISION and POLICY_FLAGS.
set -euo pipefail
GPU="${1:?gpu index}"; PORT="${2:-8010}"
NDP=$(echo "$GPU" | tr ',' '\n' | wc -l)   # a comma list = one data-parallel replica per GPU
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE/../.."; source stage1/local_paths.sh
MODEL="${POLICY_MODEL:-Qwen/Qwen3-8B}"; REV="${POLICY_REVISION:-b968826d9c46dd6066d109eabc6255188de91218}"
[ -f "$HF_HOME/hub/models--${MODEL/\//--}/snapshots/$REV/config.json" ] || { echo "$MODEL@$REV not in $HF_HOME"; exit 1; }
export CUDA_VISIBLE_DEVICES="$GPU" HF_HUB_OFFLINE=1 VLLM_ALLOW_RUNTIME_LORA_UPDATING=True VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
exec "$VLLM_VENV/bin/python" -m vllm.entrypoints.openai.api_server --model "$MODEL" --revision "$REV" --served-model-name "$MODEL" ${POLICY_FLAGS:-} \
  --data-parallel-size "$NDP" --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization "${GPU_UTIL:-0.85}" \
  --enable-lora --max-lora-rank 16 --max-loras "${MAX_LORAS:-12}" --max-cpu-loras "${MAX_CPU_LORAS:-64}" \
  --host 127.0.0.1 --port "$PORT" >> "$HERE/vllm_policy_${PORT}.log" 2>&1
