#!/usr/bin/env bash
# run_outputs.sh - validation outputs of packages 4 (p4-1206), 2 (p1-1205) and 3 (p3-1205) on the 22 validation CTs with
# the final repository's test kit (scripts/test_model.sh: deployed inference path, official scores on raw and
# hole-filled labels, review panels). Package archives are the staged copies on this VM, checked against handoff.json.
# Packages 2 and 4 are then compared with the validation scores that decided them (score caches of 6 Dec, key
# a14ee1086b6caec6). Package 3 was trained on all 22 volumes: its scores are in-sample and have nothing to compare with.
set -uo pipefail
B=/root/vesuvius-work/final-test-1206
R=$B/repo
LOG=$B/run_outputs.log
C=/root/vesuvius-work/post/p4-1206
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
cd "$R" || exit 2
source scripts/common.sh
log "START run_outputs (repo $R, python $PY)"
for spec in p4-1206:P4:p4_ens_tta p1-1205:P2:ens_tta p3-1205:P3:-; do
  IFS=: read -r lab name src <<< "$spec"
  S=/root/vesuvius-work/kaggle-test/stage-$lab
  Z=$S/dataset/vesuvius-sheet-assets.zip
  want=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['archive_sha256'])" "$S/handoff.json")
  got=$(sha256sum "$Z" | cut -d' ' -f1)
  if [ "$want" != "$got" ]; then log "FAIL $lab archive sha256 $got != handoff $want"; continue; fi
  log "$lab ($name) archive sha256 OK $got"
  O=$B/$lab
  scripts/test_model.sh --choice "$Z" --workers 8 --out "$O" >> "$B/$lab.console.log" 2>&1
  rc=$?
  log "$lab test_model.sh exit $rc ($(tail -n 12 "$B/$lab.console.log" | grep -m1 '== test_model.sh' || echo 'no verdict line'))"
  if [ "$src" != "-" ] && [ -f "$O/plan.json" ] && [ -f "$O/scores_raw.json" ]; then
    "$PY" -B scripts/testkit.py expected --plan "$O/plan.json" --entry "hole-filled:$C/${src}_closed" \
      --entry "raw:$C/${src}_raw" --manifest "$VAL_MANIFEST" --output "$O/expected_scores.csv" \
      --note "$name = package $lab: validation scores of its probabilities (VM, 6 Dec 2026, post_ft256.sh) with the official v15 metric; all 22 CTs are out of sample for both members" >> "$LOG" 2>&1
    "$PY" -B scripts/testkit.py report --out "$O" --expected "$O/expected_scores.csv" --tol 0.001 >> "$B/$lab.console.log" 2>&1
    log "$lab comparison with the deciding validation scores: exit $? ($("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['verdict'])" "$O/summary.json" 2>/dev/null))"
  fi
done
log "END run_outputs"
