#!/usr/bin/env bash
# ft256b_cutoff.sh SUPERVISOR_PID - cut-off of 4 Dec (dec5_plan.md): if ft256b is not training by 16:00, stop its
# supervisor (colab_resume.sh ft256b, by PID after checking its argv) so the Colab slot stays free for ft192c (which
# cannot start after 03:30). Never stops it mid-setup: waits for a running session_from_drive.sh fb1* to end, and only
# acts within 10 min after a failed attempt (the supervisor then sleeps 15 min). Events: logs/colab_events.log.
W=$HOME/vesuvius-work; E=$W/logs/colab_events.log; X=$W/colab; P=${1:?usage: ft256b_cutoff.sh SUPERVISOR_PID}
ev() { echo "$(date -Is) COLAB FT256B $*" >> $E; }
started() { grep -q "ft256b started on" $X/colab_resume_ft256b.log 2>/dev/null || grep -q "RESUME ft256b: ft256b started on" $E; }
setup_running() { ps -eo args | awk '$2 ~ /session_from_drive[.]sh$/ && $3 ~ /^fb1/ {f=1} END {exit !f}'; }
ev "cut-off armed: if ft256b is not training by 16:00, its supervisor (PID $P) is stopped so ft192c keeps the GPU slot"
while [ $(date +%s) -lt $(date -d 'today 16:00' +%s) ]; do started && { ev "cut-off: ft256b is training; nothing to do"; exit 0; }; sleep 60; done
end=$(( $(date +%s) + 3600 ))
while [ $(date +%s) -lt $end ]; do
  started && { ev "cut-off: ft256b is training; nothing to do"; exit 0; }
  if ! setup_running; then
    last=$(grep "attempt .* failed: stopping" $X/colab_resume_ft256b.log | tail -1 | cut -c1-8)
    age=$(( $(date +%s) - $(date -d "today $last" +%s 2>/dev/null || echo 0) ))
    if [ -n "$last" ] && [ $age -ge 0 ] && [ $age -lt 600 ]; then
      args=$(ps -o args= -p $P 2>/dev/null)
      case "$args" in
        *"colab_resume.sh ft256b fb1 start"*) kill $P && ev "cut-off: ft256b not training by 16:00 (Colab A100/G4 capacity); supervisor $P stopped; ft192c keeps the slot" ;;
        "") ev "cut-off: supervisor $P already gone" ;;
        *) ev "cut-off: PID $P is no longer the ft256b supervisor ($args); nothing stopped" ;;
      esac
      exit 0
    fi
  fi
  sleep 30
done
ev "cut-off: could not find a safe moment between attempts by 17:00; nothing stopped (check by hand)"
