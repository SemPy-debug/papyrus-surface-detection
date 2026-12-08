#!/usr/bin/env bash
# wait_post_ft256.sh - runs post_ft256.sh (R3 measurement, R4 verdict) as soon as start_ft256.sh logs
# "FT256 END wise50 ready"; gives up if start_ft256.sh logs a FAIL line. Detached on the VM.
R=/root/vesuvius-work
until grep -q "FT256 END wise50 ready" $R/logs/arms.txt; do
  grep -q "FT256 FAIL" $R/logs/arms.txt && { echo "$(date -Is) FT256POST not started: ft256 failed" >> $R/logs/arms.txt; exit 1; }
  sleep 60
done
bash $R/ft256/post_ft256.sh
