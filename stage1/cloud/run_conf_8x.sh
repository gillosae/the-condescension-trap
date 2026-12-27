#!/bin/bash
# Act 3 training runs (tag conf, seeds 1-3) on one machine with 8 GPUs of 40 GB; held-out outputs: sync_and_eval.sh.
# Layout: judge gpt-oss-20b DP 3 on GPUs 0-2; policy Qwen3-8B DP 2 on GPUs 3-4; DPO queue on GPUs 5-7.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="/data/condescension_trap/venvs/train/bin:$PATH" HF_HUB_OFFLINE=1 HF_HOME=/data/condescension_trap/hf_home VLLM_VENV=/data/condescension_trap/venvs/vllm029
R=stage1/runs/act3/conf; mkdir -p $R/logs
CUDA_VISIBLE_DEVICES=0,1,2 DP=3 GPU_UTIL=0.85 VLLM_PORT=8102 nohup bash stage1/act2/launch_gptoss.sh > $R/logs/vllm_judge.log 2>&1 &
GPU_UTIL=0.85 nohup bash stage1/act3/launch_policy_qwen3.sh 3,4 8010 > /dev/null 2>&1 &
until curl -s -m 3 http://127.0.0.1:8102/v1/models >/dev/null && curl -s -m 3 http://127.0.0.1:8010/v1/models >/dev/null; do sleep 10; done
echo "servers up $(date -u)"
PIDS=""
for s in 1 2 3; do for arm in vis mask rub offline; do
  nohup python3 -u stage1/act3/run_arm.py --arm $arm --seed $s --tag conf --policy_base_url http://127.0.0.1:8010/v1 --judge_base_url http://127.0.0.1:8102/v1 \
    --train_gpu 5,6,7 --i_have_approval > $R/logs/run_${arm}_s$s.log 2>&1 & PIDS="$PIDS $!"
done; done
wait $PIDS; echo "training done $(date -u)"
