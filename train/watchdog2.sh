#!/usr/bin/env bash
# watchdog2.sh TAG CFG RESUME_SCRIPT — restart one training run (START/END lines tagged TAG in logs/arms.txt,
# configuration CFG) from its last checkpoint if it exits abnormally: CONT=--c RESUME_SCRIPT. Stops after a normal
# finish (END TAG exit=0) or 5 restarts. Matches the run by configuration so other trainings do not mask a crash.
source "$(dirname "$0")/../tools/env.sh"; cd "$W"; tag=$1; cfg=$2; script=$3; base=$(wc -l < logs/arms.txt); restarts=0
log() { echo "$(date -Is) WATCHDOG $tag $*" >> logs/arms.txt; }
running() { pgrep -f "run_training Dataset701_Papyrus $cfg 1 -tr" > /dev/null; }
sleep 600                                                     # let the first start (and compile) begin
while true; do
  sleep 120; running && continue; sleep 30; running && continue
  last=$(tail -n +$((base+1)) logs/arms.txt | grep -E " END $tag " | tail -1)
  ls results-$tag/Dataset701_Papyrus/*__SheetPlans__$cfg/fold_1/checkpoint_final.pth > /dev/null 2>&1 && { log "run finished (checkpoint_final.pth present); watchdog exits"; exit 0; }
  if echo "$last" | grep -q "exit=0"; then log "run finished normally; watchdog exits"; exit 0; fi
  if [ $restarts -ge 5 ]; then log "FAIL: 5 restarts used, giving up (last: ${last:-no END line})"; exit 1; fi
  restarts=$((restarts+1)); log "not running (last: ${last:-no END line}); restart $restarts from checkpoint_latest"
  tail -30 logs/$tag.log > logs/crash_${tag}_$restarts.txt 2>/dev/null
  CONT=--c $script >> logs/watchdog_$tag.out 2>&1; sleep 600
done
