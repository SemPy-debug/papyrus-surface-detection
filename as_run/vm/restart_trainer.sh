#!/usr/bin/env bash
# restart_trainer.sh [REASON] — restart the 128^3 run with the current code and settings, losing no epochs. nnU-Net
# prints "Epoch N" only after the previous epoch's saves (checkpoint_latest.pth and its EMA sibling) have returned, so
# the trainer is stopped once a new "Epoch N" with N % 10 == 0 appears after a checkpoint_latest save and the EMA file
# reads as a complete archive; a save at a multiple of 100 epochs is skipped (the eval loop copies that one). Resumes
# via start_resume.sh and re-arms the watchdog, so that the END line of this deliberate stop is not read as a finish.
cd $HOME/vesuvius-work; source env.sh > /dev/null 2>&1
reason=${1:-code update}
D=results-final/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres/fold_1; P="[n]nunetv2.run.run_training Dataset701_Papyrus 3d_fullres 1 "
log() { echo "$(date -Is) RESTART $*" >> logs/arms.txt; }
epoch() { grep -oE ": Epoch [0-9]+ *$" $(ls -t $D/training_log_*.txt | head -1) | tail -1 | grep -oE "[0-9]+"; }
log "armed ($reason): waits for the next complete checkpoint_latest save"
while true; do
  m0=$(stat -c %Y $D/checkpoint_latest.pth)
  until [ "$(stat -c %Y $D/checkpoint_latest.pth)" != "$m0" ]; do sleep 2; done
  e0=$(epoch)
  until [ "$(epoch)" != "$e0" ]; do sleep 1; done
  ep=$(epoch)
  [ $((ep % 10)) -eq 0 ] || { log "unexpected epoch $ep after a save; waiting for the next one"; continue; }
  [ $((ep % 100)) -eq 0 ] && { log "save at epoch $ep belongs to the eval loop; waiting for the next one"; continue; }
  if [ -f $D/checkpoint_latest_ema.pth ] && ! python -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).close()" $D/checkpoint_latest_ema.pth 2>/dev/null; then
    log "EMA file not a complete archive at epoch $ep; waiting for the next save"; continue
  fi
  break
done
pkill -f "$P"
for i in $(seq 1 30); do pgrep -f "$P" > /dev/null || break; sleep 2; done
pgrep -f "$P" > /dev/null && { pkill -9 -f "$P"; sleep 3; }
log "stopped the trainer at the start of epoch $ep (saves complete); resuming ($reason)"
./start_resume.sh >> logs/watchdog.out 2>&1
sleep 5; pgrep -f "$P" > /dev/null && log "resumed (pid $(pgrep -of "$P"))" || log "FAIL: trainer not running after restart"
w=$(ps -eo pid=,args= | awk '$2 == "bash" && $3 == "./watchdog.sh" {print $1}')
[ -n "$w" ] && kill $w; sleep 1
(setsid nohup ./watchdog.sh < /dev/null >> logs/watchdog.out 2>&1 &)
sleep 2; log "watchdog re-armed (old pid ${w:-none}, new pid $(ps -eo pid=,args= | awk '$2 == "bash" && $3 == "./watchdog.sh" {print $1}'))"
