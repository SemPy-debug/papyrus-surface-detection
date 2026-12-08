#!/usr/bin/env bash
# run_ridge.sh (5 Dec): identity harness check on 3 volumes, then ridge thinning r=1 and r=1.5 on the 22 volumes
# (package 2's probabilities, hole-filled labels), 4 workers under logs/score.lock. Report-only.
W=$HOME/vesuvius-work; F=<project-drive>; MPY=$F/work/metric/venv/bin/python; D=$W/scratch/try-1205
CFG=$W/kaggle/post-p1-1205.json; REF=$W/post/vm_ens_tta_p1-1205_closed; MAN=$W/data/val_closed/manifest.csv
export PYTHONDONTWRITEBYTECODE=1
cd $F
run() { name=$1; extra=$2; shift 2
  echo "$(date +%T) START $name"
  flock $W/logs/score.lock env PYTHONPATH=$F nice -n 5 $MPY -B $D/try_extra.py --prob $W/prob/vm_ens_tta --manifest $MAN \
    --config $CFG --extra "$extra" --out $W/post/try-1205/$name --ref $REF --workers 4 "$@" 2>&1 | tail -2
  echo "$(date +%T) END $name"; }
run identity3 '{"op": "identity"}' --ids 850790699 2770853879 572077733
run ridge_s1_r1 '{"op": "ridge", "sigma": 1.0, "r": 1.0}'
run ridge_s1_r15 '{"op": "ridge", "sigma": 1.0, "r": 1.5}'
echo "$(date +%T) ALL DONE"
