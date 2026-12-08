#!/usr/bin/env bash
# vm_setup_env.sh — build the training venv (Python 3.12, torch 2.15.0+cu132, nnU-Net 2.8.1 pins from the laptop).
set -euo pipefail
export PATH=/root/.local/bin:$PATH UV_CACHE_DIR=/root/vesuvius-work/cache/uv UV_PYTHON_INSTALL_DIR=/root/vesuvius-work/cache/python
cd /root/vesuvius-work
uv python install 3.12 3.11
uv venv venv --python 3.12 --seed
uv pip install --python venv/bin/python "torch==2.15.0+cu132" "torchvision==0.29.2+cu132" --index-url https://download.pytorch.org/whl/cu132
uv pip install --python venv/bin/python -r vm_requirements.txt
SP=$(venv/bin/python -c "import nnunetv2,os;print(os.path.dirname(nnunetv2.__file__))")/training/nnUNetTrainer/variants/sheet
mkdir -p $SP; touch $SP/__init__.py
cat > $SP/nnUNetTrainerSheet.py <<'PY'
# Shim: expose the project's sheet trainers to nnU-Net's trainer discovery.
from nnunet_comparison.trainers.nnUNetTrainerSheet import (  # noqa: F401
    nnUNetTrainerSheetBase, nnUNetTrainerSheetSSL, nnUNetTrainerSheetGeo, nnUNetTrainerSheetGeoFast,
    nnUNetTrainerSheetGeoScratch)
PY
echo "ENV READY $(date -Is)"
