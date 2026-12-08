#!/usr/bin/env bash
# launch_after_audit.sh — package 3 (decision_bar 5 Dec 14:43): waits until the sealed audit has scored all three
# frozen packages (RESERVE_STATUS line in logs/audit7-sealed*.out), then uploads the 7 sealed scroll-44430 volumes to
# the VM (SHA-256 checked on both ends), preprocesses them (ft786/prep786.py add), appends fold 3 (prep786.py split) and
# starts ft786/start_ft786.sh detached on the VM. Gives up at 16:00 if the audit has not finished. Log: logs/ft786_launch.log
L=$HOME/vesuvius-work/logs/ft786_launch.log
log() { echo "$(date '+%H:%M:%S') $*" >> $L; }
V=$(grep -rhoE "^\s*V=root@[0-9.]+" $HOME/vesuvius-work/scratch/*.sh | head -1 | sed -E 's/^\s*V=//')
S="$HOME/vesuvius-work/vmssh $V"
M=<project-drive>/runs/sealed7/p1all-1205/manifest_raw.csv
D=/root/vesuvius-work/data/sealed44430
log "armed: waiting for RESERVE_STATUS (sealed audit finished)"
until grep -qE '^RESERVE_STATUS ' $HOME/vesuvius-work/logs/audit7-sealed*.out 2>/dev/null; do
  [ $(date +%s) -gt $(date -d 'today 16:00' +%s) ] && { log "FAIL the audit has not finished by 16:00: nothing uploaded"; exit 1; }
  sleep 30
done
log "audit finished: $(grep -hE '^RESERVE_STATUS ' $HOME/vesuvius-work/logs/audit7-sealed*.out | tail -1 | cut -c1-160)"
[ $(tail -n +2 $M | wc -l) -eq 7 ] || { log "FAIL $M does not list 7 volumes"; exit 1; }
timeout 60 $S "mkdir -p $D" < /dev/null || { log "FAIL mkdir on the VM"; exit 1; }
echo "id,image,label" > <tmp>/sealed7_vm.csv
tail -n +2 $M | while IFS=, read -r id scroll split img lab; do
  [ "$scroll" = 44430 ] || { log "FAIL $id is not from scroll 44430"; exit 1; }
  for pair in "$img:${id}_img.tif" "$lab:${id}_lab.tif"; do
    src=${pair%%:*}; dst=$D/${pair##*:}
    want=$(sha256sum "$src" | cut -c1-64)
    timeout 600 $S "cat > $dst.part && mv $dst.part $dst" < "$src" || { log "FAIL upload $src"; exit 1; }
    got=$(timeout 120 $S "sha256sum $dst" < /dev/null | cut -c1-64)
    [ "$want" = "$got" ] || { log "FAIL checksum $dst ($want vs $got)"; exit 1; }
  done
  echo "$id,$D/${id}_img.tif,$D/${id}_lab.tif" >> <tmp>/sealed7_vm.csv
  log "uploaded $id (image and label, SHA-256 equal)"
done || exit 1
[ $(tail -n +2 <tmp>/sealed7_vm.csv | wc -l) -eq 7 ] || { log "FAIL not all 7 uploaded"; exit 1; }
timeout 60 $S "cat > /root/vesuvius-work/ft786/sealed7.csv" < <tmp>/sealed7_vm.csv
out=$(timeout 900 $S < /dev/null 'source /root/vesuvius-work/env.sh >/dev/null 2>&1; cd /root/vesuvius-work/ft786 && python prep786.py add sealed7.csv && python prep786.py split' 2>&1)
rc=$?; log "prep: $(echo "$out" | tail -3 | tr '\n' ' ')"
[ $rc -eq 0 ] || { log "FAIL prep786.py add/split (exit $rc)"; exit 1; }
timeout 60 $S < /dev/null 'cd /root/vesuvius-work && setsid nohup bash ft786/start_ft786.sh < /dev/null > logs/start_ft786.out 2>&1 & echo started' >> $L 2>&1
sleep 120
log "VM after 2 min: $(timeout 60 $S < /dev/null 'tail -n 2 /root/vesuvius-work/logs/arms.txt; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader' 2>&1 | tr '\n' ' ' | cut -c1-300)"
log "LAUNCH DONE"
