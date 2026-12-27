#!/bin/bash
# vLLM environment (vllm029: vLLM 0.29.0, Python 3.10) and Hugging Face cache, sourced by the vLLM launchers.
# An exported VLLM_VENV or HF_HOME wins; otherwise the first existing location below is used.
CT_SSD=/data/condescension_trap
if [ -z "${VLLM_VENV:-}" ]; then
  for d in "$CT_SSD/venvs/vllm029" /venv/vllm; do [ -d "$d" ] && { VLLM_VENV="$d"; break; }; done
fi
if [ -z "${HF_HOME:-}" ]; then
  for d in "$CT_SSD/hf_home" /workspace/hf_home; do [ -d "$d" ] && { HF_HOME="$d"; break; }; done
fi
: "${VLLM_VENV:?no vLLM venv found; set VLLM_VENV}"; : "${HF_HOME:?no HF cache found; set HF_HOME}"
export VLLM_VENV HF_HOME
# With the $CT_SSD environment, GPU peer-to-peer is off (NCCL_P2P_DISABLE); tensor-parallel launchers add
# --disable-custom-all-reduce when CT_NO_P2P is set.
if [ "$VLLM_VENV" = "$CT_SSD/venvs/vllm029" ]; then export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}" CT_NO_P2P=1; fi
