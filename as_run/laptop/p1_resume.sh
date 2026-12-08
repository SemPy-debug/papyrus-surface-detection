#!/usr/bin/env bash
# p1_resume.sh BASE — resume p1_early.sh after its grid was paused for the A/B scoring (dec5_plan.md, "pause the grid"):
# the same grid v6 command (its cache keeps the work done), then the two rule-1 checks (raw-label score, plane-fill
# amendment b) and "P1EARLY finished". Appends to logs/p1_early.out and logs/p1_early.log. Written 4 Dec 20:16 from the
# review of the evening fixes (LAPTOP-2); run detached: setsid nohup scratch/p1_resume.sh <base> < /dev/null > /dev/null 2>&1 &
base=${1:?usage: p1_resume.sh BASE}
source $HOME/vesuvius-work/env.sh; cd <project-drive>; export PYTHONPATH=<project-drive>
MPY=<project-drive>/work/metric/venv/bin/python; O=$W/logs/p1_early.out
log() { echo "$(date '+%a %H:%M:%S') $*" >> $O; }
out=$W/post/p1_${base}_closed_v6
# grid v6 from scratch is 440 (no toggle accepted) to 814 (one, as in the rehearsal) or more evaluations, ~1.9-3.5 h with
# 4 workers, and it holds logs/score.lock throughout. A late start only warns; stopping it is a manual decision.
[ $(date +%s) -gt $(date -d '2026-12-05 08:30' +%s) ] && log "WARNING: grid v6 starts after 08:30 and may end after 12:00"
log "start grid v6 against the closed labels on prob/vm_$base (waits for logs/score.lock)"
flock $W/logs/score.lock nice -n 5 $MPY -m nnunet_comparison.tune_postprocess --prob $W/prob/vm_$base \
  --manifest $W/data/val_closed/manifest.csv --split val --out $out --grid v6 --workers 4 >> $W/logs/p1_early.log 2>&1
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
  m=$(python3 -c "import json, sys; t = (sys.stdin.read().strip().splitlines() or [''])[-1]; d = json.loads(t) if t.startswith('{') else {}; print({k: d.get(k) for k in ('mean', 'topo', 'sdice', 'voi', 'n')})" <<< "$r" 2>&1)
  log "RAW-LABEL closed config on vm_$base: $m"
  log "VM raw-label tuning for comparison: $(grep "TUNED $base grid" $W/logs/vm_events.log | tail -1 | grep -oE '"mean": [0-9.]+' | tail -1)"
  if grep -q '"plane_fill": true' $out/best.json; then
    log "plane-fill amendment (b): $($MPY $W/scratch/plane_fill_check.py $out 2>&1 | tr '\n' ' ' | cut -c1-400)"
  else log "plane-fill amendment: best config has plane_fill false (nothing to check)"; fi
fi
log "P1EARLY finished"
