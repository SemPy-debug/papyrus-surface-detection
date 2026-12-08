#!/usr/bin/env bash
# start_ft.sh — start (or with CONT=--c resume) the larger-patch fine-tune (192^3, batch 2) from snapshots/final128.pth.
# Env: FT_TAG (ft192), FT_CFG (3d_fullres_192), FT_EPOCHS (250), FT_LR (0.005), FT_COMPILE (t), DA (16), FT_INIT.
source "$(dirname "$0")/../tools/env.sh"; cd "$W"
cfg=${FT_CFG:-3d_fullres_192}; tag=${FT_TAG:-ft192}
if pgrep -f "run_training Dataset701_Papyrus $cfg 1 -tr" > /dev/null; then
  echo "$(date -Is) START-FT refused: a $cfg run is already training" >> logs/arms.txt; exit 1; fi
if [ -z "${CONT:-}" ] && [ -z "${FORCE:-}" ] && ls results-$tag/Dataset701_Papyrus/*/fold_1/checkpoint_latest.pth > /dev/null 2>&1; then
  echo "$(date -Is) START-FT refused: results-$tag already holds a run (CONT=--c resumes, FORCE=1 overrides)" >> logs/arms.txt; exit 1; fi
TAG=${FT_TAG:-ft192} EPOCHS=${FT_EPOCHS:-250} INIT_CKPT=${FT_INIT:-$W/snapshots/final128.pth} LR=${FT_LR:-0.005} \
  WARMUP=10 COMPILE=${FT_COMPILE:-t} SAVE_EVERY=5 DA=${DA:-16} CONT=${CONT:-} SHEET_EMA=${FT_EMA:-0.9998} \
  setsid nohup "$P/train/run_final.sh" nnUNetTrainerSheetSSL 0,0,0 0 ${FT_CFG:-3d_fullres_192} < /dev/null > /dev/null 2>&1 &
