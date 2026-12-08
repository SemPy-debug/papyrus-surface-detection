#!/usr/bin/env bash
# score_gate.sh (5 Dec 2026, report-only): waits for gate_rg.py to finish all 22 volumes, then scores rg_gate on the
# hole-filled labels under logs/score.lock and compares it with the same-environment shipped arm and with rg_base.
set -u
W=$HOME/vesuvius-work; F=<project-drive>; MPY=$F/work/metric/venv/bin/python; D=$W/scratch/try-1205
M=$W/post/try-1205/rg_masks_vm_ens_tta; S=$W/post/try-1205/rg_scores_vm_ens_tta
export PYTHONPATH=$F PYTHONDONTWRITEBYTECODE=1
cd $F
until [ "$(ls $M/rg_gate/*.npz 2>/dev/null | wc -l)" -ge 22 ]; do sleep 20; done
echo "$(date +%T) gate masks complete"
flock $W/logs/score.lock nice -n 5 $MPY -B $D/score_masks.py --masks $M --manifest $W/data/val_closed/manifest.csv --labels closed --out $S --arms rg_gate --workers 5 | tail -n 1
until [ "$(ls $S/shipped_closed/cache/*.json 2>/dev/null | wc -l)" -ge 22 ]; do sleep 20; done
echo "$(date +%T) COMPARE closed rg_gate vs shipped-same-env: $($MPY -m nnunet_comparison.compare_dirs $S/shipped_closed $S/rg_gate_closed 2>&1 | tail -n 1 | cut -c1-200)"
echo "$(date +%T) COMPARE closed rg_gate vs rg_base: $($MPY -m nnunet_comparison.compare_dirs $S/rg_base_closed $S/rg_gate_closed 2>&1 | tail -n 1 | cut -c1-200)"
echo "$(date +%T) GATE DONE"
