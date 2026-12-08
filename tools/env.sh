# tools/env.sh — sourced by every shell script of this repository (bash). Reads <repo>/.env (a copy of env.example)
# and fills in a default for every setting left unset, so nothing here depends on one machine's paths.
#   source tools/env.sh        # interactive use, from the repository root
# Exports: REPO (= P, the code), WORK_DIR (= W, large outputs), the nnU-Net folders, data and manifest paths, the
# encoder checkpoint, the scorer location (METRIC_DIR, MPY) and the Kaggle packaging settings.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$REPO/.env" ]; then set -a; . "$REPO/.env"; set +a; fi
: "${WORK_DIR:=$HOME/vesuvius-work}"
: "${nnUNet_raw:=$WORK_DIR/data/raw}"
: "${nnUNet_preprocessed:=$WORK_DIR/data/preprocessed}"
: "${nnUNet_results:=$WORK_DIR/results}"
: "${DATA_DIR:=$WORK_DIR/data/full-competition}"
: "${VAL_MANIFEST:=$WORK_DIR/data/val_all/manifest.csv}"
: "${MONITOR_MANIFEST:=$WORK_DIR/data/val_raw/manifest.csv}"
: "${SSL_CKPT:=$WORK_DIR/ssl3d/DKFZ_MAE_ResEncL.pth}"
: "${TRAIN_VENV:=$WORK_DIR/venv}"
: "${METRIC_DIR:=$REPO/work/metric}"
: "${MPY:=$METRIC_DIR/venv/bin/python}"
: "${KAGGLE_OWNER:=}"
: "${KAGGLE_CLI:=kaggle}"
: "${SHEET_WHEELHOUSE:=$REPO/artifacts/kaggle-v174-cp313-projected-wheels}"
W="$WORK_DIR"; P="$REPO"
export REPO P WORK_DIR W nnUNet_raw nnUNet_preprocessed nnUNet_results DATA_DIR VAL_MANIFEST MONITOR_MANIFEST SSL_CKPT
export TRAIN_VENV METRIC_DIR MPY KAGGLE_OWNER KAGGLE_CLI SHEET_WHEELHOUSE
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$WORK_DIR/cache}" TORCH_HOME="${TORCH_HOME:-$WORK_DIR/cache/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$WORK_DIR/cache/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$WORK_DIR/cache/inductor}"
export TMPDIR="${TMPDIR:-$WORK_DIR/tmp}"
if [ -x "$TRAIN_VENV/bin/python" ]; then export PATH="$TRAIN_VENV/bin:$PATH"; fi
mkdir -p "$WORK_DIR/logs" "$TMPDIR" 2>/dev/null || true
