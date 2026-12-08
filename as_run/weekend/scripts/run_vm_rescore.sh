#!/usr/bin/env bash
# run_vm_rescore.sh (5 Dec 2026, on the VM): the 12:14 rule's one-time re-score on data/val_minfix of the 11:26 arms
# that were scored on the hole-filled labels only (ridge thinning r 1 / 1.5, bridge cut split_core 0.7 / 0.8).
# Report-only: P2 is decided (decision_bar 12:59).
set -u
R=/root/vesuvius-work; S=$R/scratch-1205; MPY=$R/metric/venv/bin/python; O=$R/post/rg-1205
export PYTHONPATH=$R/code PYTHONDONTWRITEBYTECODE=1
cd $R/code
echo "$(date +%T) START re-score (load $(cut -d' ' -f1 /proc/loadavg))"
run() { $MPY -B $S/try_extra3.py --prob $R/prob/ens_tta --manifest $S/man_minfix.csv --config "$2" --extra "$3" \
          --out $O/$1_minfix --workers 6 2>&1 | grep -vE "Warning|warn" | tail -n 1 | cut -c1-300 | sed "s/^/$1 /"; }
run ridge1 $R/kaggle/post-p1-1205.json '{"op": "ridge", "sigma": 1.0, "r": 1.0}'
run ridge15 $R/kaggle/post-p1-1205.json '{"op": "ridge", "sigma": 1.0, "r": 1.5}'
run split07 $S/split07.json '{"op": "identity"}'
run split08 $S/split08.json '{"op": "identity"}'
echo "$(date +%T) VM RESCORE ALL DONE"
