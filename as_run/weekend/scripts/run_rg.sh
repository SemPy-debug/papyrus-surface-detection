#!/usr/bin/env bash
# run_rg.sh (5 Dec 2026, report-only): runner-up global interpolation on our probabilities vs the shipped config.
# gen_rg.py (training venv, numba) -> score_masks.py (metric venv) on hole-filled and raw labels -> compare_dirs.
set -u
source $HOME/vesuvius-work/env.sh
W=$HOME/vesuvius-work; F=<project-drive>; MPY=$F/work/metric/venv/bin/python; TPY=$W/venv/bin/python
D=$W/scratch/try-1205; PROB=${1:-vm_ens_tta}
M=$W/post/try-1205/rg_masks_$PROB; S=$W/post/try-1205/rg_scores_$PROB
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$F
cd $F
echo "$(date +%T) START run_rg $PROB (free: $(free -g | awk '/Mem/{print $7}') GB)"
flock $W/logs/score.lock bash -c "
  nice -n 5 $TPY -B $D/gen_rg.py --prob $W/prob/$PROB --manifest $W/data/val_closed/manifest.csv \
    --config $W/kaggle/post-p1-1205.json --out $M --workers 6 &&
  echo \"\$(date +%T) GEN DONE\" &&
  nice -n 5 $MPY -B $D/score_masks.py --masks $M --manifest $W/data/val_closed/manifest.csv --labels closed --out $S --workers 5 &&
  echo \"\$(date +%T) CLOSED SCORED\"
"
REF=$W/post/${PROB}_p1-1205_closed
for arm in shipped rg_base rg_pub; do
  [ -d $S/${arm}_closed ] || continue
  echo "$(date +%T) COMPARE closed $arm vs shipped-same-env: $($MPY -m nnunet_comparison.compare_dirs $S/shipped_closed $S/${arm}_closed 2>&1 | tail -1 | cut -c1-200)"
  [ -d $REF ] && echo "$(date +%T) COMPARE closed $arm vs shipped cache: $($MPY -m nnunet_comparison.compare_dirs $REF $S/${arm}_closed 2>&1 | tail -1 | cut -c1-200)"
done
flock $W/logs/score.lock nice -n 5 $MPY -B $D/score_masks.py --masks $M --manifest $W/data/val_all/manifest.csv --labels raw --out $S --workers 5 | tail -1
for arm in rg_base rg_pub; do
  [ -d $S/${arm}_raw ] && echo "$(date +%T) COMPARE raw $arm vs shipped-same-env: $($MPY -m nnunet_comparison.compare_dirs $S/shipped_raw $S/${arm}_raw 2>&1 | tail -1 | cut -c1-200)"
done
echo "$(date +%T) RG ALL DONE"
