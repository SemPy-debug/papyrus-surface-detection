#!/usr/bin/env bash
# run_vm_minfix.sh (5 Dec 2026, report-only, on the VM): scores the remaining package-2 arms on the test-like labels
# (data/val_minfix): the laptop's rg_base/rg_gate/rg_pub masks, the local rgl_pub masks, the cheap research ops and the
# log-odds fusion (recomputed from probabilities by try_extra2.py), then package 1's shipped/rg_base masks.
set -u
R=/root/vesuvius-work; S=$R/scratch-1205; MPY=$R/metric/venv/bin/python; O=$R/post/rg-1205
export PYTHONPATH=$R/code PYTHONDONTWRITEBYTECODE=1
sed 's#<home>/vesuvius-work#/root/vesuvius-work#g' $R/data/val_minfix/manifest.csv > $S/man_minfix.csv
cd $S
echo "$(date +%T) START (load $(cut -d' ' -f1 /proc/loadavg))"
$MPY -B score_masks.py --masks $O/lap_masks_ens_tta --manifest man_minfix.csv --labels minfix --out $O/scores_ens_tta --arms rg_gate rg_base rg_pub --workers 8 > $S/score_lap_minfix.log 2>&1
echo "$(date +%T) SCORED laptop arms minfix: $(grep -c v15 $S/score_lap_minfix.log)"
$MPY -B score_masks.py --masks $O/rgl_masks_ens_tta --manifest man_minfix.csv --labels minfix --out $O/scores_ens_tta --arms rgl_pub --workers 8 > $S/score_rgl_minfix.log 2>&1
echo "$(date +%T) SCORED rgl_pub minfix: $(grep -c v15 $S/score_rgl_minfix.log)"
cd $R/code
for X in '{"op": "octant"}' '{"op": "gauss"}' '{"op": "shell"}'; do
  n=$(echo "$X" | sed -E 's/.*"op": "([a-z]+)".*/\1/')
  $MPY -B $S/try_extra2.py --prob $R/prob/ens_tta --manifest $S/man_minfix.csv --config $R/kaggle/post-p1-1205.json \
    --extra "$X" --out $O/x_${n}_ens_tta_minfix --workers 8 2>&1 | grep -vE "Warning|warn" | tail -n 1 | cut -c1-300
done
[ -d $R/prob/ens_tta_logit ] && $MPY -B $S/try_extra2.py --prob $R/prob/ens_tta_logit --manifest $S/man_minfix.csv \
  --config $R/kaggle/post-p1-1205.json --extra '{"op": "identity"}' --out $O/x_logit_ens_tta_minfix --workers 8 2>&1 | grep -vE "Warning|warn" | tail -n 1 | cut -c1-300
cd $S
$MPY -B score_masks.py --masks $O/rg_masks_ft192all_ens_rp22 --manifest man_minfix.csv --labels minfix --out $O/scores_ft192all_ens_rp22 --arms shipped rg_base --workers 8 > $S/score_p1_minfix.log 2>&1
echo "$(date +%T) SCORED p1 arms minfix: $(grep -c v15 $S/score_p1_minfix.log)"
echo "$(date +%T) VM MINFIX ALL DONE"
