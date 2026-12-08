#!/usr/bin/env bash
# ft192all_compare.sh ALL_NAME BASE_NAME CFG_JSON — the pre-registered ft192all check (logs/decision_bar.md, 4 Dec 10:10).
# Pulls the VM prediction folders prob/ALL_NAME (ft192all, the 9 scroll-44430 validation CTs) and prob/BASE_NAME (its
# ft192 counterpart: same checkpoint variant, tile step and mirroring), applies the final package's post-processing
# CFG_JSON to each, scores both on those 9 CTs against the hole-filled labels (primary) and the raw labels, and compares
# them with compare_dirs. Verdict: ft192all ships unless its hole-filled-label mean is more than 0.005 below ft192's.
# score.lock, 5 workers. Log: logs/ft192all_compare.out (last line: VERDICT ...).
source $HOME/vesuvius-work/env.sh; cd <project-drive>; export PYTHONPATH=<project-drive>
MPY=<project-drive>/work/metric/venv/bin/python; O=$W/logs/ft192all_compare.out
log() { echo "$(date +%H:%M:%S) $*" | tee -a $O; }
a=${1:?usage: ft192all_compare.sh ALL_NAME BASE_NAME CFG_JSON}; b=${2:?}; cfg=${3:?}; tag=$(basename $cfg .json)
[ -s $cfg ] || { log "FAIL no post-processing file $cfg"; exit 1; }
[ -d $W/prob/vm_$a ] || $W/scratch/pull_vm_prob.sh $a vm_$a 9 >> $O 2>&1 || { log "FAIL pulling $a"; exit 1; }
[ -d $W/prob/vm_$b ] || $W/scratch/pull_vm_prob.sh $b vm_$b 22 >> $O 2>&1 || { log "FAIL pulling $b"; exit 1; }
ids=$(ls $W/prob/vm_$a/*.npy | xargs -n1 basename | sed 's/\.npy$//' | sort)
[ $(echo "$ids" | wc -l) -eq 9 ] || { log "FAIL expected 9 volumes in prob/vm_$a"; exit 1; }
verdict=
for gt in closed raw; do
  src=$W/data/val_all/manifest.csv; [ $gt = closed ] && src=$W/data/val_closed/manifest.csv
  m=$W/tmp/ft192all_9_$gt.csv; head -1 $src > $m
  for i in $ids; do grep "^$i," $src >> $m; done
  [ $(($(wc -l < $m) - 1)) -eq 9 ] || { log "FAIL the $gt manifest lacks some of the 9 volumes"; exit 1; }
  for n in $a $b; do
    o=$W/post/vm_${n}_${tag}_9$gt
    [ $(ls $o/cache/*.json 2>/dev/null | wc -l) -ge 9 ] || flock $W/logs/score.lock nice -n 5 $MPY -m nnunet_comparison.score_fixed \
      --prob $W/prob/vm_$n --manifest $m --config $cfg --out $o --workers 5 > /dev/null 2>> $W/logs/ft192all_compare.err \
      || { log "FAIL scoring $n ($gt)"; exit 1; }
  done
  line=$($MPY -m nnunet_comparison.compare_dirs $W/post/vm_${b}_${tag}_9$gt $W/post/vm_${a}_${tag}_9$gt 2>&1 | tail -1)
  log "COMPARE ft192all ($a) vs ft192 ($b), $tag, $gt labels: $line"
  if [ $gt = closed ]; then
    d=$(echo "$line" | sed -nE 's/.*volumes: ([-+][0-9.]+).*/\1/p')
    [ -n "$d" ] || { log "FAIL could not read the paired change"; exit 1; }
    verdict=$(python3 -c "import sys; print('ft192 ships (ft192all more than 0.005 below)' if float(sys.argv[1]) < -0.005 else 'ft192all ships')" "$d")
  fi
done
log "VERDICT $verdict"
