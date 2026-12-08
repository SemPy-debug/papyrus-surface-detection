#!/usr/bin/env bash
# score_minfix.sh (5 Dec 2026, report-only): re-scores the package-2 arms on the test-like labels (data/val_minfix,
# decision_bar 12:14) under logs/score.lock: the shipped baseline first, then the candidates.
set -u
W=$HOME/vesuvius-work; F=<project-drive>; MPY=$F/work/metric/venv/bin/python; D=$W/scratch/try-1205
M=$W/post/try-1205/rg_masks_vm_ens_tta; S=$W/post/try-1205/rg_scores_vm_ens_tta
export PYTHONPATH=$F PYTHONDONTWRITEBYTECODE=1
cd $F
for arm in shipped rgl_union rg_union rgl_base; do
  flock $W/logs/score.lock nice -n 5 $MPY -B $D/score_masks.py --masks $M --manifest $W/data/val_minfix/manifest.csv --labels minfix --out $S --arms $arm --workers 5 | tail -n 1
  [ $arm = shipped ] && continue
  echo "$(date +%T) COMPARE minfix $arm vs shipped: $($MPY -m nnunet_comparison.compare_dirs $S/shipped_minfix $S/${arm}_minfix 2>&1 | tail -n 1 | cut -c1-200)"
done
echo "$(date +%T) MINFIX LAPTOP DONE"
