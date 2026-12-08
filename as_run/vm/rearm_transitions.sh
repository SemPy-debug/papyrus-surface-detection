#!/usr/bin/env bash
# rearm_transitions.sh — restart the two waiting transition scripts after their files were replaced (by PID, so no
# pattern can match this script's own command line); both only wait at this point and log "armed" again.
cd $HOME/vesuvius-work
for name in transition_vm.sh transition_ft.sh; do
  pids=$(ps -eo pid=,args= | awk -v n="bash ./$name" 'index($0, n) {print $1}')
  [ -n "$pids" ] && kill $pids
  sleep 1
  (setsid nohup ./$name < /dev/null > logs/${name%.sh}.out 2>&1 &)
  echo "$(date -Is) RESTART $name re-armed with EMA candidates (old pids: ${pids:-none})" >> logs/arms.txt
done
