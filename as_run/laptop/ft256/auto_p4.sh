#!/usr/bin/env bash
# auto_p4.sh - waits for post_ft256.sh's verdict on the VM (logs/arms.txt); on "VERDICT R4 PASS" runs b_p4.sh, which
# only builds (no publishing, no submission); on an R4 FAIL or any ft256 / post failure line it stops. Gives up at
# Sun 6 Dec 16:00 CET (the R6 cut-off is 18:00). Log: logs/auto_p4.out.
W=$HOME/vesuvius-work
V=$(grep -rhoE "^\s*V=root@[0-9.]+" $W/scratch/*.sh | head -1 | sed -E 's/^\s*V=//')
log() { echo "$(date +%T) $*"; }
END=$(date -d '2026-12-06 16:00' +%s)
log "waiting for the R4 verdict"
while :; do
  s=$(timeout 60 $W/vmssh $V 'grep -E "FT256POST (VERDICT|FAIL|not started)|FT256 FAIL" /root/vesuvius-work/logs/arms.txt | tail -1' < /dev/null 2>/dev/null)
  case "$s" in
    *"VERDICT R4 PASS"*) log "$s"; break ;;
    *FAIL*|*"not started"*) log "$s"; log "STOP: no build"; exit 1 ;;
  esac
  [ $(date +%s) -gt $END ] && { log "STOP: no verdict by 16:00"; exit 1; }
  sleep 120
done
$W/scratch/ft256/b_p4.sh
