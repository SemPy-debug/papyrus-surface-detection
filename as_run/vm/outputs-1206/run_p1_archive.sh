#!/usr/bin/env bash
# run_p1_archive.sh - package 1 (p1all-1205) from its staged Kaggle archive with the final repository's test kit, as
# run_outputs.sh did for packages 2, 4 and 3 on 6 Dec: archive SHA-256 against handoff.json, then scripts/test_model.sh
# --choice ARCHIVE (deployed inference path, official scores, comparison with package 1's expected scores
# configs/expected_scores.csv, tolerance 0.001). Then the masks are compared voxel by voxel with the 5 Dec run
# (final-test-1205/out/masks, inference from configs/final_choice.json).
set -uo pipefail
B=/root/vesuvius-work/final-test-1206
R=$B/repo
LOG=$B/run_p1_archive.log
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
cd "$R" || exit 2
source scripts/common.sh
lab=p1all-1205
S=/root/vesuvius-work/kaggle-test/stage-$lab
Z=$S/dataset/vesuvius-sheet-assets.zip
want=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['archive_sha256'])" "$S/handoff.json")
got=$(sha256sum "$Z" | cut -d' ' -f1)
[ "$want" = "$got" ] || { log "FAIL $lab archive sha256 $got != handoff $want"; exit 1; }
log "START $lab (package 1) archive sha256 OK $got"
O=$B/$lab
scripts/test_model.sh --choice "$Z" --workers 8 --out "$O" >> "$B/$lab.console.log" 2>&1
rc=$?
log "$lab test_model.sh exit $rc ($(tail -n 12 "$B/$lab.console.log" | grep -m1 '== test_model.sh' || echo 'no verdict line'))"
"$PY" -B - "$O/masks" /root/vesuvius-work/final-test-1205/out/masks >> "$LOG" 2>&1 <<'PY'
import sys
from pathlib import Path
import numpy as np, tifffile
a, b = Path(sys.argv[1]), Path(sys.argv[2])
names = sorted(p.name for p in a.glob("*.tif"))
same, tot_diff, tot = 0, 0, 0
for n in names:
    x = tifffile.imread(a / n) > 0; y = tifffile.imread(b / n) > 0
    d = int(np.count_nonzero(x != y)); tot_diff += d; tot += x.size; same += d == 0
    print(f"mask {n}: {d} of {x.size} voxels differ")
print(f"MASKS archive run vs 5 Dec run: {same} of {len(names)} identical; {tot_diff} of {tot} voxels differ in all")
PY
log "END $lab"
