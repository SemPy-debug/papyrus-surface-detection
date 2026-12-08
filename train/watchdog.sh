#!/usr/bin/env bash
# watchdog.sh — VM: if the final 128^3 run stops before its checkpoint_final.pth exists (crash or kill), restart it from
# its last checkpoint via start_main.sh (same settings, CONT=--c). Exits once checkpoint_final.pth exists and the run is gone,
# or after 5 restarts. It decides by the checkpoint, not by the END line (run_final.sh logged exit=0 for every exit
# before the 3 Dec fix), and it watches only the 3d_fullres run, so the 192^3 fine-tune cannot mask a crash.
source "$(dirname "$0")/../tools/env.sh"; cd "$W"; restarts=0
D=results-final/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres/fold_1
log() { echo "$(date -Is) WATCHDOG $*" >> logs/arms.txt; }
running() { pgrep -f "run_training Dataset701_Papyrus 3d_fullres 1 -tr" > /dev/null; }
log "watchdog (checkpoint-based) armed for the final 128^3 run"
while true; do
  sleep 120; running && continue; sleep 30; running && continue
  if [ -s $D/checkpoint_final.pth ]; then log "final run finished (checkpoint_final.pth present); watchdog exits"; exit 0; fi
  if [ $restarts -ge 5 ]; then log "FAIL: 5 restarts used, giving up"; exit 1; fi
  restarts=$((restarts+1)); log "training not running and no checkpoint_final.pth; restart $restarts from checkpoint_latest"
  tail -30 logs/final.log > logs/crash_$restarts.txt 2>/dev/null
  EPOCHS=${EPOCHS:-4000} CONT=--c "$P/train/start_main.sh" >> logs/watchdog.out 2>&1
  sleep 300
done
