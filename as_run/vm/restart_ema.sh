#!/usr/bin/env bash
# restart_ema.sh — restart the 128^3 run with the EMA trainer setting, losing no epochs: wait until nnU-Net has just
# written checkpoint_latest.pth (every 10 epochs), stop the trainer and its workers, and resume via start_resume.sh
# (which now sets SHEET_EMA). The eval loop is replaced by the new eval_loop.sh (same name, adds EVALEMA lines).
cd $HOME/vesuvius-work
D=results-final/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres/fold_1; P="[n]nunetv2.run.run_training Dataset701_Papyrus 3d_fullres 1 "
log() { echo "$(date -Is) RESTART $*" >> logs/arms.txt; }
pkill -f "[e]val_loop.sh 100"; sleep 2; (setsid nohup ./eval_loop.sh 100 < /dev/null > logs/eval_loop.out 2>&1 &)
log "eval loop replaced (adds EVALEMA); waiting for the next checkpoint_latest save"
m0=$(stat -c %Y $D/checkpoint_latest.pth)
until [ "$(stat -c %Y $D/checkpoint_latest.pth)" != "$m0" ]; do sleep 2; done
s1=0; until [ "$(stat -c %s $D/checkpoint_latest.pth)" = "$s1" ]; do s1=$(stat -c %s $D/checkpoint_latest.pth); sleep 3; done
ep=$(grep -oE ": Epoch [0-9]+ *$" $(ls -t $D/training_log_*.txt | head -1) | tail -1 | grep -oE "[0-9]+")
pkill -f "$P"
for i in $(seq 1 30); do pgrep -f "$P" > /dev/null || break; sleep 2; done
pgrep -f "$P" > /dev/null && { pkill -9 -f "$P"; sleep 3; }
log "stopped the trainer during epoch $ep (checkpoint_latest just saved); resuming with SHEET_EMA"
./start_resume.sh >> logs/watchdog.out 2>&1
sleep 5; pgrep -f "$P" > /dev/null && log "resumed (pid $(pgrep -of "$P"))" || log "FAIL: trainer not running after restart"
