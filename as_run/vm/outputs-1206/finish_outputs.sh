#!/usr/bin/env bash
# finish_outputs.sh - after run_outputs.sh: (1) installs the final repository's scripts/testkit.py (accepts the
# sheet-wise labels of tools/make_minfix_labels.py; SHA-256 checked) into the VM repo copy, (2) re-reports package 3
# against no expected scores (in-sample on all 22 volumes: NOT CHECKED), (3) scores the deployed validation masks of
# packages 1, 4, 2 and 3 against the sheet-wise labels (testkit.py score: the unchanged scrollsurf.evaluate CLI).
# Package 1's masks are the test-kit masks of 5 Dec (final-test-1205/out/masks).
set -uo pipefail
B=/root/vesuvius-work/final-test-1206
R=$B/repo
LOG=$B/finish_outputs.log
M=/root/vesuvius-work/scratch-1205/man_minfix.csv
TK_SHA=cf972b7004befd7225ea7cd4f3cdae2e95de052bbecd154122a39f20df46f08a
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
log "START finish_outputs: waiting for END run_outputs"
until grep -q "END run_outputs" $B/run_outputs.log 2>/dev/null; do sleep 30; done
got=$(sha256sum $B/upload/testkit.py | cut -d' ' -f1)
[ "$got" = "$TK_SHA" ] || { log "FAIL upload/testkit.py sha256 $got != $TK_SHA"; exit 2; }
cp -p $R/scripts/testkit.py $B/upload/testkit.py.before && cp $B/upload/testkit.py $R/scripts/testkit.py
log "installed scripts/testkit.py ($TK_SHA)"
cd "$R" || exit 2
source scripts/common.sh
"$PY" -B scripts/testkit.py report --out $B/p3-1205 --expected none > $B/p3-1205.report_none.log 2>&1
log "p3-1205 re-report exit $? $(grep -m1 -E 'NOT CHECKED|PASS|FAIL' $B/p3-1205.report_none.log | cut -c1-160)"
for spec in p1all-1205:/root/vesuvius-work/final-test-1205/out p4-1206:$B/p4-1206 p1-1205:$B/p1-1205 p3-1205:$B/p3-1205; do
  lab=${spec%%:*}; O=${spec#*:}
  n=$(ls "$O/masks" 2>/dev/null | grep -c '\.tif$')
  if [ "$n" != 22 ]; then log "SKIP $lab: $n masks in $O/masks"; continue; fi
  mkdir -p "$B/sheetwise/$lab"
  "$PY" -B scripts/testkit.py score --manifest "$M" --masks "$O/masks" --labels sheet-wise \
    --output "$B/sheetwise/$lab/scores_sheet-wise.json" --work "$B/sheetwise/$lab" --metric-dir "$METRIC_DIR" --workers 10 \
    >> "$B/sheetwise/$lab/console.log" 2>&1
  log "$lab sheet-wise exit $? $(tail -n 1 "$B/sheetwise/$lab/console.log" | cut -c1-200)"
done
log "END finish_outputs"
