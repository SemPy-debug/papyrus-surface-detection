#!/usr/bin/env bash
# start_ft256b.sh — starts the 256^3 fine-tune (job ft256b in session fb1: 3d_fullres_256b1, batch 1, 250 epochs, LR
# 0.005, warm-up 10, EMA 0.9998, raw labels, i.e. the VM's ft192 recipe at the winners' third patch size) from the Colab
# branch's final weights average, once arm1 has trained it: waits for pull_branch_ckpt.sh's "branch weights:
# checkpoint_final_ema.pth pulled" event (file in runs/colab-branch, loads with finite weights), copies the file to
# Drive (models/init/branchema_final.pth, MD5 compared), waits for a free Colab GPU slot while colab/gpu_slots.txt says
# 1 and another A100 session is listed, then starts colab_resume.sh ft256b fb1 start (detached). Gives up with an ALERT
# if the weights are not there by 16:00 or no slot frees up by 18:00 (later it would delay the hole-filled run).
# Gate (decision_bar.md, 4 Dec): the branch must beat its own start. Once scratch/ens_branch.sh has compared branchema
# with VM EMA ep1500 on both configurations (x15, x6; logs/ens_branch.out), a mean gain <= 0 on either stops ft256b
# (supervision stop file, then Drive unmount and a verified session stop); no verdict within 4 h: ft256b keeps running.
# Events: logs/colab_events.log ("COLAB FT256B ..."); log: colab/start_ft256b.log.
source $HOME/vesuvius-work/env.sh
E=$W/logs/colab_events.log; X=$W/colab; L=$X/start_ft256b.log; P=projects:vesuvius-project
F=<project-drive>/runs/colab-branch/checkpoint_final_ema.pth
ev() { echo "$(date -Is) COLAB FT256B $*" >> $E; echo "$(date +%T) $*" >> $L; }
exec 8> $X/start_ft256b.lock; flock -n 8 || { echo "start_ft256b.sh already runs" >&2; exit 1; }
ev "armed: waits for the Colab branch's final weights average (about 12:00), then starts the 256^3 fine-tune ft256b"
until grep -q "branch weights: checkpoint_final_ema.pth pulled" $E && [ -s $F ]; do
  grep -qE "ALERT branch weights: (training failed|checkpoint_final_ema.pth could not)" $E && {
    ev "ALERT the branch weights average is not available (see the branch weights events): ft256b not started"; exit 1; }
  [ $(date +%s) -gt $(date -d 'today 16:00' +%s) ] && { ev "ALERT the branch weights average was not pulled by 16:00: ft256b not started"; exit 1; }
  sleep 120
done
ok=0
for try in 1 2 3; do
  rclone copyto $F $P/models/init/branchema_final.pth --retries 3 >> $L 2>&1
  [ "$(rclone md5sum $P/models/init/branchema_final.pth 2>>$L | cut -d' ' -f1)" = "$(md5sum $F | cut -d' ' -f1)" ] && { ok=1; break; }
  sleep 60
done
[ $ok -eq 1 ] || { ev "ALERT branchema weights could not be copied to Drive with a matching MD5: ft256b not started"; exit 1; }
sha=$(sha256sum $F | cut -c1-16)
ev "branchema weights in Drive as models/init/branchema_final.pth (sha256 $sha)"
waited=0
while [ "$(cat $X/gpu_slots.txt 2>/dev/null)" = 1 ]; do
  o=$(timeout 120 colab sessions 2>/dev/null) || { sleep 120; continue; }
  grep "Hardware: A100" <<<"$o" | grep -qv "^\[fb1" || break
  [ $waited -eq 0 ] && ev "waiting for the Colab GPU slot ($(grep 'Hardware: A100' <<<"$o" | cut -d' ' -f1 | tr '\n' ' ')is still running; one GPU session at a time)"
  waited=1
  [ $(date +%s) -gt $(date -d 'today 18:00' +%s) ] && { ev "ALERT no Colab GPU slot became free by 18:00: ft256b not started"; exit 1; }
  sleep 180
done
( cd $X && export TRIES=12 && exec setsid nohup ./colab_resume.sh ft256b fb1 start > $X/colab_resume_ft256b.stdout 2>&1 < /dev/null ) 8>&- &
sleep 60
grep -q "start: ft256b" $E && ev "START ft256b handed to colab_resume.sh (session fb1; init branchema $sha)" \
  || ev "ALERT colab_resume.sh ft256b did not start (see colab/colab_resume_ft256b.stdout)"
B=$W/logs/ens_branch.out; t0=$(date +%s)
until [ $(grep -c "COMPARE branchema vs its start VM ema_ep1500" $B 2>/dev/null) -ge 2 ]; do
  [ $(( $(date +%s) - t0 )) -gt 14400 ] && { ev "no branch gate verdict within 4 h (logs/ens_branch.out): ft256b keeps running"; exit 0; }
  sleep 120
done
bad=""
for c in m7_med15_lut_d2k m7_med6_lut_d2k; do
  m=$(grep "COMPARE branchema vs its start VM ema_ep1500 ($c)" $B | tail -1 | sed -nE 's/.*volumes: ([-+][0-9.]+).*/\1/p')
  ev "branch gate ($c): branchema vs its start ${m:-unreadable}"
  awk -v m="$m" 'BEGIN { exit !(m != "" && m + 0 > 0) }' || bad="$bad $c"
done
if [ -n "$bad" ]; then
  ev "ALERT branch gate failed ($bad): the branch does not beat its start, so ft256b (started from it) is stopped"
  touch $X/colab_resume_ft256b.stop
  timeout 900 colab-drive unmount -s fb1 >> $L 2>&1
  for i in 1 2 3 4 5 6; do
    timeout 120 colab stop -s fb1 >> $L 2>&1; sleep 20
    o=$(timeout 120 colab sessions 2>/dev/null) && ! grep -q "^\[fb1" <<<"$o" && { ev "fb1 stopped (gate)"; exit 0; }
    sleep 30
  done
  ev "ALERT could not confirm that fb1 stopped (check colab sessions; it uses credits)"
else
  ev "branch gate passed on both configurations: ft256b continues"
fi
