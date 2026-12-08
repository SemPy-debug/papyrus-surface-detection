#!/usr/bin/env bash
# try_pp.sh NAME CONFIG_JSON [PROB_DIR_NAME] [LABELS] (5 Dec, research follow-up; report-only, nothing shipped from here):
# scores one post-processing config on the 22 validation volumes (default: package 2's probabilities vm_ens_tta,
# hole-filled labels), 5 metric workers under logs/score.lock, then pairs it against the shipped config's cache.
set -u
source $HOME/vesuvius-work/env.sh
W=$HOME/vesuvius-work; F=<project-drive>; MPY=$F/work/metric/venv/bin/python
name=$1; cfg=$2; prob=${3:-vm_ens_tta}; lv=${4:-closed}
man=$W/data/val_closed/manifest.csv; [ "$lv" = raw ] && man=$W/data/val_all/manifest.csv
ref=$W/post/${prob}_p1-1205_$lv; [ "$prob" = vm_ens_tta ] && [ "$lv" = raw ] && ref=$W/post/p1_ens_tta_closedcfg_raw
out=$W/post/try-1205/${name}_${prob}_$lv
[ -s "$cfg" ] || { echo "no config $cfg"; exit 2; }
export PYTHONDONTWRITEBYTECODE=1
cd $F
echo "$(date +%T) START $name ($prob, $lv)"
flock $W/logs/score.lock env PYTHONPATH=$F nice -n 5 $MPY -B -m nnunet_comparison.score_fixed --prob $W/prob/$prob \
  --manifest $man --split val --config $cfg --out $out --workers 5 2>&1 | tail -1 | cut -c1-250
echo "$(date +%T) COMPARE vs shipped: $(PYTHONPATH=$F $MPY -m nnunet_comparison.compare_dirs $ref $out 2>&1 | tail -1 | cut -c1-250)"
