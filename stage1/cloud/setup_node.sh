#!/bin/bash
# Prepare a GPU machine for the Act 3 runs: the two environments from the lock files, Qwen3-8B and gpt-oss-20b at their pinned
# revisions, and the link /data/condescension_trap -> <root> that the config's checkpoint_root expects. Needs Ubuntu, NVIDIA driver
# >= 580 (CUDA 13 torch) and the repository at <root>/repo. Run as root: bash stage1/cloud/setup_node.sh <root on the large disk>
set -euo pipefail
ROOT="${1:?root dir on the large disk of the machine}"
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1); echo "driver $drv"
[ "${drv%%.*}" -ge 580 ] || { echo "NVIDIA driver $drv < 580: the vLLM venv needs CUDA 13 (torch 2.13+cu130); choose an image with driver >= 580"; exit 1; }
mkdir -p "$ROOT"/{hf_home,venvs,act3_ckpt,repo} /data
ln -sfn "$ROOT" /data/condescension_trap
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"
uv python install 3.10
L="$ROOT/repo/stage1/cloud"
[ -x "$ROOT/venvs/vllm029/bin/python" ] || uv venv -p 3.10 "$ROOT/venvs/vllm029"
uv pip install --python "$ROOT/venvs/vllm029/bin/python" -r "$L/requirements_vllm029.lock" --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu130
[ -x "$ROOT/venvs/train/bin/python" ] || uv venv -p 3.10 "$ROOT/venvs/train"
uv pip install --python "$ROOT/venvs/train/bin/python" -r "$L/requirements_train.lock" --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu128
export HF_HOME="$ROOT/hf_home"
"$ROOT/venvs/vllm029/bin/python" -m huggingface_hub.commands.huggingface_cli download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 >/dev/null 2>&1 \
  || "$ROOT/venvs/vllm029/bin/hf" download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218
"$ROOT/venvs/vllm029/bin/python" -m huggingface_hub.commands.huggingface_cli download openai/gpt-oss-20b --revision 6cee5e81ee83917806bbde320786a8fb61efebee >/dev/null 2>&1 \
  || "$ROOT/venvs/vllm029/bin/hf" download openai/gpt-oss-20b --revision 6cee5e81ee83917806bbde320786a8fb61efebee
"$ROOT/venvs/train/bin/python" -c "import torch, transformers, peft; print('train env', torch.__version__, transformers.__version__, peft.__version__, torch.cuda.device_count(), 'GPUs')"
"$ROOT/venvs/vllm029/bin/python" -c "import vllm, torch; print('vllm env', vllm.__version__, torch.__version__)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "setup done"
