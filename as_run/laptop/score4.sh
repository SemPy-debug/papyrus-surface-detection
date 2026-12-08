#!/usr/bin/env bash
# score4.sh NAME [CFG...] — score prob/NAME on the 22 validation volumes with each post-processing configuration
# (default m7_med15_lut_d2k and m7_med6_lut_d2k) against the raw labels (post/NAME_CFG, as everywhere so far) and the
# hole-filled labels (post/NAME_CFG_closed); a complete existing output (22 cached volumes) is kept. score.lock (held
# for all runs), 5 workers. Prints one RESULT line per run (also appended to logs/score4.out).
source $HOME/vesuvius-work/env.sh; cd <project-drive>; export PYTHONPATH=<project-drive>
MPY=<project-drive>/work/metric/venv/bin/python
n=${1:?usage: score4.sh NAME [CFG...]}; shift; cfgs=${*:-m7_med15_lut_d2k m7_med6_lut_d2k}
locked=""   # score.lock is taken once, before the first run that has work, and held for all runs (fd 9): a job waiting
            # for the lock (p1_early's grid) cannot take it between two runs and delay the rest by hours
for c in $cfgs; do
  for gt in raw closed; do
    m=$W/data/val_all/manifest.csv; o=$W/post/${n}_$c; [ $gt = closed ] && { m=$W/data/val_closed/manifest.csv; o=${o}_closed; }
    if [ $(ls $o/cache/*.json 2>/dev/null | wc -l) -ge 22 ]; then r="(kept)"; else
      [ -n "$locked" ] || { exec 9> $W/logs/score.lock; flock 9; locked=1; }
      r=$(nice -n 5 $MPY -m nnunet_comparison.score_fixed --prob $W/prob/$n --manifest $m \
          --config $W/post/cfgs/$c.json --out $o --workers 5 2>>$W/logs/score4.err | tail -1 | python3 -c "
import json, sys
d = json.loads(sys.stdin.read() or '{}'); print({k: d.get(k) for k in ('mean', 'topo', 'sdice', 'voi', 'n')})" 2>/dev/null)
    fi
    echo "$(date +%H:%M:%S) RESULT $n $c $gt: $r" | tee -a $W/logs/score4.out
  done
done
