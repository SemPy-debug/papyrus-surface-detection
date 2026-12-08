#!/usr/bin/env bash
# setup_env.sh — the training environment as built on the A100 VM: a Python 3.12 venv (uv) at $TRAIN_VENV with
# torch 2.15.0+cu132 and torchvision 0.29.2+cu132, the pinned nnU-Net 2.8.1 stack (requirements.txt), and the shim
# that exposes the trainers in nnunet_comparison/trainers to nnU-Net's trainer discovery (train/install_shim.sh).
# TORCH_SPEC and TORCH_INDEX override the PyTorch build (choose the CUDA build that matches the driver). Idempotent.
set -euo pipefail
source "$(dirname "$0")/../tools/env.sh"
command -v uv > /dev/null || { echo "setup_env.sh needs uv on PATH (https://docs.astral.sh/uv/)" >&2; exit 1; }
export UV_CACHE_DIR="${UV_CACHE_DIR:-$W/cache/uv}" UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$W/cache/python}"
uv python install 3.12
[ -x "$TRAIN_VENV/bin/python" ] || uv venv "$TRAIN_VENV" --python 3.12 --seed
uv pip install --python "$TRAIN_VENV/bin/python" ${TORCH_SPEC:-"torch==2.15.0+cu132" "torchvision==0.29.2+cu132"} \
  --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu132}"
uv pip install --python "$TRAIN_VENV/bin/python" -r "$P/requirements.txt"
"$P/train/install_shim.sh" "$TRAIN_VENV/bin/python"
echo "training environment ready: $TRAIN_VENV"
