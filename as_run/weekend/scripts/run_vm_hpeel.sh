#!/usr/bin/env bash
# run_vm_hpeel.sh (5 Dec 2026, on the VM): the registered hpeel grid (decision_bar 12:32), tau {0.5, 0.7} x layers {1, 2},
# on prob/ens_tta with package A's shipped config; val_minfix first (primary), then val_closed.
set -u
R=/root/vesuvius-work; S=$R/scratch-1205; MPY=$R/metric/venv/bin/python; O=$R/post/rg-1205
export PYTHONPATH=$R/code PYTHONDONTWRITEBYTECODE=1
cd $R/code
echo "$(date +%T) START hpeel grid (nproc $(nproc), load $(cut -d' ' -f1 /proc/loadavg))"
for L in minfix closed; do
  for tau in 0.5 0.7; do
    for layers in 1 2; do
      $MPY -B $S/try_extra3.py --prob $R/prob/ens_tta --manifest $S/man_$L.csv --config $R/kaggle/post-p1-1205.json \
        --extra "{\"op\": \"hpeel\", \"tau\": $tau, \"layers\": $layers}" --out $O/hp_${tau}_${layers}_$L --workers 8 2>&1 \
        | grep -vE "Warning|warn" | tail -n 1 | cut -c1-300 | sed "s/^/$L /"
    done
  done
done
echo "$(date +%T) VM HPEEL ALL DONE"
