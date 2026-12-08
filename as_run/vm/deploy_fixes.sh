#!/usr/bin/env bash
# deploy_fixes.sh — VM, 3 Dec: install the safety fixes (*.new) and re-arm what reads them. run_final.sh reports the
# trainer's real exit status; watchdog.sh/watchdog2.sh decide "finished" by checkpoint_final.pth; start_ft.sh refuses a
# second fine-tune; transition_ft.sh can roll back to the 128^3 choice. Files are replaced by mv (running bash processes
# keep reading their old copy); the watchdog and the two waiting transitions are restarted by PID.
cd $HOME/vesuvius-work
for f in run_final watchdog watchdog2 start_ft transition_ft; do bash -n $f.sh.new || { echo "syntax error in $f.sh.new"; exit 1; }; done
for f in run_final watchdog watchdog2 start_ft transition_ft; do cp -p $f.sh $f.sh.bak_1203; mv $f.sh.new $f.sh; chmod +x $f.sh; done
old=$(ps -eo pid=,args= | awk '$2=="bash" && $3=="./watchdog.sh" {print $1}')
[ -n "$old" ] && kill $old; sleep 1
(setsid nohup ./watchdog.sh < /dev/null > logs/watchdog_main.out 2>&1 &)
./rearm_transitions.sh
sleep 3; echo "$(date -Is) RESTART safety fixes installed (exit status, checkpoint-based watchdogs, fine-tune guard, 128^3 rollback); old watchdog pid ${old:-none}" >> logs/arms.txt
ps -eo pid=,args= | awk '$2=="bash" && $3 ~ /^\.\/(watchdog|transition_vm|transition_ft|eval_loop)/ {print $1, $3, $4}'
pgrep -f "run_training Dataset701_Papyrus 3d_fullres 1 -tr" > /dev/null && echo "main run training: yes"
tail -4 logs/arms.txt | cut -c1-150
