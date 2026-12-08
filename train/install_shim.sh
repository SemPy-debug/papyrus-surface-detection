#!/usr/bin/env bash
# install_shim.sh [PYTHON] — expose the trainers in nnunet_comparison/trainers to nnU-Net's trainer discovery
# (-tr nnUNetTrainerSheetSSL) by writing three one-line import modules into PYTHON's installed nnunetv2 package
# (nnunetv2/training/nnUNetTrainer/variants/sheet/). PYTHONPATH must contain the repository when nnU-Net runs.
# Used by train/setup_env.sh; on Colab: bash /content/code/train/install_shim.sh python
set -euo pipefail
PY=${1:-python}
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SP=$("$PY" -c "import nnunetv2, os; print(os.path.dirname(nnunetv2.__file__))")/training/nnUNetTrainer/variants/sheet
mkdir -p "$SP"; touch "$SP/__init__.py"
cat > "$SP/nnUNetTrainerSheet.py" <<'PY'
# Shim: expose the project's sheet trainers to nnU-Net's trainer discovery (PYTHONPATH must contain the repository).
from nnunet_comparison.trainers.nnUNetTrainerSheet import (  # noqa: F401
    nnUNetTrainerSheetBase, nnUNetTrainerSheetSSL, nnUNetTrainerSheetGeo, nnUNetTrainerSheetGeoFast,
    nnUNetTrainerSheetGeoScratch)
PY
cat > "$SP/nnUNetTrainerSheetGap.py" <<'PY'
# Shim: expose the gap-weighted trainer to nnU-Net's trainer discovery.
from nnunet_comparison.trainers.nnUNetTrainerSheetGap import nnUNetTrainerSheetGap  # noqa: F401
PY
cat > "$SP/nnUNetTrainerSheetSqueeze.py" <<'PY'
# Shim: expose the squeeze-augmented trainer to nnU-Net's trainer discovery.
from nnunet_comparison.trainers.nnUNetTrainerSheetSqueeze import nnUNetTrainerSheetSqueeze  # noqa: F401
PY
PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" "$PY" -c "from nnunetv2.utilities.find_class_by_name import recursive_find_python_class as f; \
import nnunetv2, os; p = os.path.join(nnunetv2.__path__[0], 'training', 'nnUNetTrainer'); \
print('trainer found:', f(p, 'nnUNetTrainerSheetSSL', 'nnunetv2.training.nnUNetTrainer').__name__)"
