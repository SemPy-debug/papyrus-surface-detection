#!/usr/bin/env bash
# p1_early.sh - Saturday's first package-1 step, started automatically instead of by hand (plan change of 4 Dec after the
# deliverables audit): when the VM logs its "final inference choice" (forwarded to logs/vm_events.log by vm_watch_run,
# expected Sat 02:15-05:00), pull that 22-CT probability folder (scratch/pull_vm_prob.sh) and run the registered
# closed-label tuning on it (grid v6 against data/val_closed, 4 workers, under logs/score.lock; ~1.9-3.5 h), then the
# two checks the package-1 rules need (4 Dec 19:00): the tuned config's score on the RAW labels (rule: the closed config
# ships unless its raw mean is > 0.005 below the VM's raw-label grid-v5 config) and plane-fill amendment (b).
# Output post/p1_<base>_closed_v6; log logs/p1_early.out. Gives up at Sat 5 Dec 10:00 (then it is run by hand).
source $HOME/vesuvius-work/env.sh; cd <project-drive>; export PYTHONPATH=<project-drive>
MPY=<project-drive>/work/metric/venv/bin/python; O=$W/logs/p1_early.out
log() { echo "$(date '+%a %H:%M:%S') $*" >> $O; }
exec 9> $W/logs/p1_early.lock; flock -n 9 || { log "another p1_early.sh holds the lock: exit"; exit 1; }
n0=$(wc -l < $W/logs/vm_events.log); dl=$(date -d '2026-12-05 10:00' +%s)
log "armed: waits for the VM's final inference choice after line $n0 of logs/vm_events.log (deadline Sat 10:00)"
base=
until [ -n "$base" ]; do
  base=$(tail -n +$((n0 + 1)) $W/logs/vm_events.log | sed -nE 's/.*final inference choice: ([A-Za-z0-9_.-]+) \(.*/\1/p' | tail -1)
  [ -n "$base" ] && break
  [ $(date +%s) -gt $dl ] && { log "deadline: no final inference choice by Sat 10:00; nothing done"; exit 1; }
  sleep 120
done
line=$(tail -n +$((n0 + 1)) $W/logs/vm_events.log | grep "final inference choice:" | tail -1 | cut -c1-300)
log "choice seen: $line"
k=0   # overnight_eval.sh may pull the same folder: never delete prob/vm_$base here; retried for up to 1 h
until [ -d $W/prob/vm_$base ] || $W/scratch/pull_vm_prob.sh $base vm_$base 22 >> $O 2>&1; do
  k=$((k + 1)); log "pull of prob/$base failed (try $k of 12)"; [ $k -ge 12 ] && break; sleep 300
done
[ $(ls $W/prob/vm_$base/*.npy 2>/dev/null | wc -l) -ge 22 ] || { log "FAIL: prob/vm_$base incomplete"; exit 1; }
out=$W/post/p1_${base}_closed_v6
# grid v6 from scratch is 440 (no toggle accepted) to 814 (one, as in the rehearsal) or more evaluations, ~1.9-3.5 h with
# 4 workers, and it holds logs/score.lock throughout. A late start only warns; stopping it is a manual decision.
[ $(date +%s) -gt $(date -d '2026-12-05 08:30' +%s) ] && log "WARNING: grid v6 starts after 08:30 and may end after 12:00"
log "start grid v6 against the closed labels on prob/vm_$base (waits for logs/score.lock)"
flock $W/logs/score.lock nice -n 5 $MPY -m nnunet_comparison.tune_postprocess --prob $W/prob/vm_$base \
  --manifest $W/data/val_closed/manifest.csv --split val --out $out --grid v6 --workers 4 > $W/logs/p1_early.log 2>&1
log "done (exit $?): $(tr -d '\n' < $out/best.json 2>/dev/null | cut -c1-400)"
$MPY - $out/report.json >> $O 2>&1 <<'PY'
import json, sys
try:
    rep = json.load(open(sys.argv[1]))
except OSError:
    sys.exit("no report.json")
for h in rep.get("history", []):
    cfg = {k: v for k, v in h["config"].items() if k in ("t_high", "t_low", "median_iter", "median_k", "dust_after",
                                                          "close_r", "close_guard", "fill3d", "plane_fill", "plug6")}
    print(f"  {h['stage']:9s} mean {h['mean']:.4f} {cfg} {h.get('paired', '')}")
PY
# Checks for the package-1 rules (decision_bar.md): raw-label score of the tuned config, and plane-fill amendment (b)
if [ -s $out/best.json ]; then
  log "raw-label score of the tuned closed config (score_fixed, val_all, waits for logs/score.lock)"
  r=$(flock $W/logs/score.lock nice -n 5 $MPY -m nnunet_comparison.score_fixed --prob $W/prob/vm_$base \
      --manifest $W/data/val_all/manifest.csv --config $out/best.json --out $W/post/p1_${base}_closedcfg_raw --workers 4 \
      2>> $W/logs/p1_early.log | tail -1)
  m=$(python3 -c "import json, sys; d = json.loads(sys.stdin.read() or '{}'); print({k: d.get(k) for k in ('mean', 'topo', 'sdice', 'voi', 'n')})" <<< "$r" 2>&1)
  log "RAW-LABEL closed config on vm_$base: $m"
  log "VM raw-label tuning for comparison: $(grep "TUNED $base" $W/logs/vm_events.log | tail -1 | cut -c1-300)"
  if grep -q '"plane_fill": true' $out/best.json; then
    log "plane-fill amendment (b): $($MPY $W/scratch/plane_fill_check.py $out 2>&1 | tr '\n' ' ' | cut -c1-400)"
  else log "plane-fill amendment: best config has plane_fill false (nothing to check)"; fi
fi
log "P1EARLY finished"
