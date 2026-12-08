#!/usr/bin/env bash
# score_union.sh (5 Dec 2026, report-only): scores rg_union on the hole-filled labels under logs/score.lock, compares it.
set -u
W=$HOME/vesuvius-work; F=<project-drive>; MPY=$F/work/metric/venv/bin/python; D=$W/scratch/try-1205
M=$W/post/try-1205/rg_masks_vm_ens_tta; S=$W/post/try-1205/rg_scores_vm_ens_tta
export PYTHONPATH=$F PYTHONDONTWRITEBYTECODE=1
cd $F
flock $W/logs/score.lock nice -n 5 $MPY -B $D/score_masks.py --masks $M --manifest $W/data/val_closed/manifest.csv --labels closed --out $S --arms rg_union --workers 5 | tail -n 1
until [ "$(ls $S/shipped_closed/cache/*.json 2>/dev/null | wc -l)" -ge 22 ]; do sleep 20; done
echo "$(date +%T) COMPARE closed rg_union vs shipped-same-env: $($MPY -m nnunet_comparison.compare_dirs $S/shipped_closed $S/rg_union_closed 2>&1 | tail -n 1 | cut -c1-200)"
echo "$(date +%T) UNION DONE"
