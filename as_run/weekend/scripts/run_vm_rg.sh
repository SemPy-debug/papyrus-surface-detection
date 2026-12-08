#!/usr/bin/env bash
# run_vm_rg.sh (5 Dec 2026, report-only, on the VM): runner-up LOCAL arms on package 2's probabilities and the
# GLOBAL arms on package 1's probabilities, then official scores on hole-filled and raw labels.
set -u
R=/root/vesuvius-work; S=$R/scratch-1205; TPY=$R/venv/bin/python; MPY=$R/metric/venv/bin/python; O=$R/post/rg-1205
export PYTHONPATH=$R/code:$S PYTHONDONTWRITEBYTECODE=1
cd $S
sed 's#<home>/vesuvius-work#/root/vesuvius-work#g' $R/data/val_closed/manifest.csv > $S/man_closed.csv
sed 's#<home>/vesuvius-work#/root/vesuvius-work#g' $R/data/val_all/manifest.csv > $S/man_raw.csv
echo "$(date +%T) START (free $(free -g | awk '/Mem/{print $7}') GB)"
$TPY -B gen_rgl.py --prob $R/prob/ens_tta --manifest man_closed.csv --config $R/kaggle/post-p1-1205.json \
  --out $O/rgl_masks_ens_tta --workers 11 > $S/gen_rgl.log 2>&1 &
$TPY -B gen_rg.py --prob $R/prob/ft192all_ens_rp22 --manifest man_closed.csv --config $R/kaggle/post-p1-1205.json \
  --out $O/rg_masks_ft192all_ens_rp22 --workers 11 > $S/gen_rg_p1.log 2>&1 &
wait
echo "$(date +%T) GEN DONE: $(grep -c ': ' $S/gen_rgl.log) local lines, $(grep -c ': ' $S/gen_rg_p1.log) p1 lines; errors: $(grep -l Traceback $S/gen_*.log | tr '\n' ' ')"
for M in rgl_masks_ens_tta rg_masks_ft192all_ens_rp22; do
  for L in closed raw; do
    $MPY -B score_masks.py --masks $O/$M --manifest man_$L.csv --labels $L --out $O/scores_${M#*masks_} --workers 10 > $S/score_${M}_$L.log 2>&1
    echo "$(date +%T) SCORED $M $L: $(grep -c 'v15' $S/score_${M}_$L.log) masks; errors: $(grep -c Traceback $S/score_${M}_$L.log)"
  done
done
echo "$(date +%T) VM RG ALL DONE"
