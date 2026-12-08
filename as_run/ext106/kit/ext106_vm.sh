#!/usr/bin/env bash
# ext106_vm.sh MODE LABEL RUN WORKERS [ATTEMPT] — VM side of scratch/ext106/ext106.sh. The laptop driver claims RUN with
# mkdir (refused if it exists), copies this kit into RUN/kit/ (one private copy per run) and starts RUN/kit/ext106_vm.sh
# detached (setsid nohup; log RUN/run.log, state RUN/STATUS, process RUN/PID = "pid boot_id starttime session").
#   MODE real: the 106 organizer volumes (data/organizer106_reportonly), report-only, once per label;
#   MODE test: two non-sealed validation CTs (2770853879 320^3, 2544642863 256^3) through the identical code path.
# Stages: package identity (archive/notebook SHA-256 = handoff.json [= laptop stage]) -> data (real: first the freeze
# gate: not before Sat 5 Dec 2026 13:00 CET, and only with the laptop driver's record RUN/kit/frozen_gate.txt for this
# label, else the organizer folder is not touched; then sha256sums.txt verified, its own SHA-256 recorded) -> label
# preflight with the scorer's reader (uint8 copy if needed; memory check and ETA from the real shapes; the run stops
# before the replay if one scorer cannot fit) -> competition-shaped input (symlinks) -> the stage's notebook replay on
# this GPU (nice; shares the GPU with training; the notebook process network-denied, no install; GPU memory of this
# run's processes sampled every 2 s) -> masks from submission.zip -> hole-filled labels (tools/make_closed_labels.py,
# the organizers' 3x3x3 closing) -> official v15 scores (scrollsurf.evaluate, metric venv, WORKERS processes capped by
# memory: 170 B per voxel of the largest volume within 70% of MemAvailable; this run's own receipt cache) against the
# labels as distributed ("raw") and hole-filled ("closed") -> record.json, scores.csv, SUMMARY.txt ->
# RESULTS_vm_only.sha256 and RESULTS.sha256 (written last, relative paths, every file but STATUS and run.log; verified
# here) -> STATUS complete.
# Writes only inside RUN. A run that ends any other way is "failed <stage>: ..." (EXIT trap; a killed or rebooted run
# is detected by the laptop driver from RUN/PID and marked failed).
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1                        # no bytecode from any python call of this run
mode=$1; label=$2; run=$3; workers=$4; attempt=${5:-1}
T=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)        # this run's kit (RUN/kit)
P=${EXT106_VMROOT:-/root/vesuvius-work}; MR=$T/metric_root; METRIC=$P/metric
MPY=$METRIC/venv/bin/python; TPY=$P/venv/bin/python; H=$T/ext106_helper.py
D106=$P/data/organizer106_reportonly; stage=$P/kaggle-test/stage-$label
FREEZE=1796472000                                       # Sat 5 Dec 2026 13:00 CET; the override is for the test sandbox only
[ -n "${EXT106_VMROOT:-}" ] && FREEZE=${EXT106_FREEZE_EPOCH:-$FREEZE}
TEST_IDS="2770853879 2544642863"
cd "$run" || exit 1
extra=$(ls -A "$run" | grep -v -x -E 'run.log|laptop_handoff.json|kit' || true)
if [ -n "$extra" ]; then echo "ext106_vm: $run is not a fresh run folder (found: $(echo $extra)); nothing done" >&2; exit 1; fi
statf() { sed 's/^.*) //' "/proc/$1/stat" 2>/dev/null; }   # after "pid (comm) ": 1 state 2 ppid 3 pgrp 4 session .. 20 starttime
f=($(statf $$)); [ ${#f[@]} -ge 20 ] || { echo "ext106_vm: cannot read /proc/$$/stat" >&2; exit 1; }; MYSID=${f[3]}
echo "$$ $(cat /proc/sys/kernel/random/boot_id) ${f[19]} $MYSID" > PID.part && mv -f PID.part PID || { echo "ext106_vm: cannot write PID" >&2; exit 1; }
S=setup; ST=$(date +%s)
status() { echo "$*" > "$run/STATUS.part" && mv -f "$run/STATUS.part" "$run/STATUS"; echo "== $(date -u +%H:%M:%SZ) $*"; }
fail() { status "failed $S: $*"; exit 1; }
begin() { S=$1; ST=$(date +%s); status "running $S"; }
end() { printf "%s\t%s\n" "$S" "$(( $(date +%s) - ST ))" >> "$run/timing.tsv"; }
hpy() { PYTHONPATH=$MR "$MPY" -B "$H" "$@"; }
on_exit() { local rc=$?; case "$(cat "$run/STATUS" 2>/dev/null)" in complete*|failed*) ;; *) status "failed $S: terminated (exit $rc)";; esac; }
trap on_exit EXIT
trap 'exit 143' TERM; trap 'exit 130' INT

begin setup
case $mode in real|test) ;; *) fail "mode must be real or test";; esac
[ -d "$stage" ] || fail "no staged package at $stage (vm/build_from_choice.sh or ext106.sh LABEL --copy-stage copies it there)"
[ -s "$P/kaggle-test/stage_private_sheet.py" ] || fail "no $P/kaggle-test/stage_private_sheet.py"
mkdir code && cp -p "$P/kaggle-test/stage_private_sheet.py" code/ || fail "snapshot of stage_private_sheet.py"
"$MPY" -B - "$run" "$label" "$mode" "$attempt" "$workers" "$stage" "$T" <<'PY' || fail "meta.json"
import hashlib, json, socket, subprocess, sys, time
from pathlib import Path
run, label, mode, attempt, workers, stage, kit = sys.argv[1:8]
def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
kitfiles = {str(p.relative_to(kit)): sha(p) for p in sorted(Path(kit).rglob("*"))
            if p.is_file() and ".cache" not in p.parts and "__pycache__" not in p.parts}
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
meta = {"label": label, "mode": mode, "attempt": int(attempt), "run": run, "host": socket.gethostname(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "workers_for_106": int(workers),
        "stage_dir": stage, "replay_script_sha256": sha(Path(run) / "code" / "stage_private_sheet.py"),
        "kit_dir": kit, "kit_sha256": kitfiles, "gpu_at_start": gpu,
        "policy": "report-only: never used for training, tuning or selection; one run per label (a technical retry is "
                  "a new attempt folder, the failed one stays on record)"}
Path(run, "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
PY
end

begin package
lh=(); [ -s "$run/laptop_handoff.json" ] && lh=(--laptop-handoff "$run/laptop_handoff.json")
hpy stage-info --stage "$stage" "${lh[@]}" > stage.json || fail "package identity check failed (stage.json)"
end

begin data
echo "id,scroll_id,image,label" > plan.csv
if [ "$mode" = real ]; then
  # freeze gate (the laptop driver checks it too): nothing below touches the organizer folder before the freeze, or
  # without the driver's frozen-package record for this label in this run's kit
  [[ $FREEZE =~ ^[0-9]+$ ]] && [ "$(date +%s)" -ge "$FREEZE" ] \
    || fail "before the freeze (Sat 5 Dec 13:00 CET, epoch $FREEZE): organizer volumes not read"
  grep -qxF "label: $label" "$T/frozen_gate.txt" 2>/dev/null \
    || fail "no frozen-package record for $label in $T/frozen_gate.txt (written by the laptop driver): organizer volumes not read"
  [ -s "$D106/sha256sums.txt" ] && [ -s "$D106/README.txt" ] || fail "README.txt or sha256sums.txt missing in $D106"
  ids=$(cd "$D106/images" && ls *.tif | sed 's/\.tif$//')
  [ "$ids" = "$(cd "$D106/labels" && ls *.tif | sed 's/\.tif$//')" ] || fail "images/ and labels/ list different IDs"
  n=$(echo "$ids" | wc -w); [ "$n" = 106 ] || fail "expected 106 volumes, found $n"
  [ "$(wc -l < "$D106/sha256sums.txt")" = 212 ] || fail "sha256sums.txt does not list 212 files"
  ( cd "$D106" && nice -n 10 sha256sum --quiet -c sha256sums.txt ) > data_verify.txt 2>&1 \
    || fail "data do not match sha256sums.txt (data_verify.txt)"
  for i in $ids; do echo "$i,organizer,$D106/images/$i.tif,$D106/labels/$i.tif" >> plan.csv; done
  "$MPY" -B - "$D106" <<'PY' > data.json || fail "data.json"
import hashlib, json, sys
from pathlib import Path
d = Path(sys.argv[1])
def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
ims = sorted((d / "images").glob("*.tif"))
print(json.dumps({"summary": {"folder": str(d), "volumes": len(ims), "sha256sums_txt_sha256": sha(d / "sha256sums.txt"),
                              "readme_txt_sha256": sha(d / "README.txt"), "verified_against_sha256sums": True,
                              "first": ims[0].stem, "last": ims[-1].stem,
                              "image_bytes": sum(p.stat().st_size for p in ims)},
                  "readme": (d / "README.txt").read_text()}, indent=1))
PY
else
  for i in $TEST_IDS; do
    r=$(grep "^$i," "$P/data/val_all/manifest.csv" | sed 's#<home>/vesuvius-work#/root/vesuvius-work#g') \
      || fail "$i not in data/val_all/manifest.csv"
    echo "$i,$(echo "$r" | cut -d, -f2),$(echo "$r" | cut -d, -f4),$(echo "$r" | cut -d, -f5)" >> plan.csv
  done
  "$MPY" -B - plan.csv <<'PY' > data.json || fail "data.json"
import csv, hashlib, json, sys
def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
rows = list(csv.DictReader(open(sys.argv[1])))
print(json.dumps({"summary": {"folder": "data/val_all (non-sealed validation CTs; TEST mode)", "volumes": len(rows)},
                  "files": {r["id"]: {"image_sha256": sha(r["image"]), "label_sha256": sha(r["label"])} for r in rows}},
                 indent=1))
PY
fi
end

begin preflight
tr=()   # real mode: the newest complete test run of this label gives the ETA its rates
if [ "$mode" = real ]; then
  for d in $(ls -1d "$P/ext106-dry/$label"-2*/ 2>/dev/null | sort -r); do
    grep -q '^complete' "$d/STATUS" 2>/dev/null && [ -s "$d/record.json" ] && { tr=(--test-record "${d%/}/record.json"); break; }
  done
fi
hpy preflight --plan plan.csv --out "$run" --stage-json stage.json --workers "$workers" "${tr[@]}" > preflight.log 2>&1 \
  || { tail -n 5 preflight.log; fail "label checks failed (preflight.json)"; }
grep -E "^(memory|ETA|WARNING|note):" preflight.log; tail -n 1 preflight.log
"$MPY" -B -c 'import json,sys; sys.exit(0 if json.load(open("preflight.json")).get("memory",{}).get("fits",True) else 1)' \
  || fail "one scorer would need more than 90% of MemAvailable (preflight.json); nothing replayed"
end

begin inputs
mkdir -p in/comp/test_images in/papyrus-surface-inputs out || fail mkdir
ln -s "$stage/dataset/vesuvius-sheet-assets.zip" in/papyrus-surface-inputs/ || fail "archive link"
{ echo id; tail -n +2 manifests/raw.csv | cut -d, -f1; } > in/comp/test.csv
tail -n +2 manifests/raw.csv | while IFS=, read -r i _ _ img _; do ln -s "$img" "in/comp/test_images/$i.tif" || exit 1; done \
  || fail "image links"
nids=$(( $(wc -l < in/comp/test.csv) - 1 ))
end

begin replay
gpus() {   # one line per sample: TS total_used | pid:MiB:tag ... (tag ours = a process of this run: same session or RUN/ in its command line)
  local t line pid mem tag cmd
  t=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)
  line="$(date +%s) $t |"
  while IFS=', ' read -r pid mem; do
    [ -n "$pid" ] || continue
    cmd=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null)
    tag=other
    [ "$(statf "$pid" | cut -d' ' -f4)" = "$MYSID" ] && tag=ours
    case $cmd in *"$run/"*) tag=ours;; esac
    line="$line $pid:$mem:$tag"
  done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
  echo "$line"
}
if [ -n "${EXT106_REHEARSE_OUT:-}" ]; then   # TEST-mode rehearsal of the later stages: no GPU, an earlier replay's output
  [ "$mode" = test ] || fail "a rehearsal is for test mode only"
  cp "$EXT106_REHEARSE_OUT/submission.zip" "$EXT106_REHEARSE_OUT/inference.json" out/ || fail "rehearsal copy"
  echo "REHEARSAL: no replay; submission.zip and inference.json copied from $EXT106_REHEARSE_OUT" | tee replay.log
  echo "{\"rehearsal_copied_from\": \"$EXT106_REHEARSE_OUT\"}" > replay_check.json
  rc=0
else
  gpus > gpu_samples.txt
  main=$$   # the sampler stops at .replay_done, or when the runner is gone (it is then re-parented), or after ~14 h
  ( me=$BASHPID; n=0; while [ ! -e "$run/.replay_done" ] && [ $n -lt 25000 ]; do
      [ "$(statf "$me" | cut -d' ' -f2)" = "$main" ] || break
      gpus >> "$run/gpu_samples.txt"; sleep 2; n=$((n+1)); done ) &
  sampler=$!
  ( source "$P/env.sh" && cd "$run" && nice -n 10 /usr/bin/time -v python -B code/stage_private_sheet.py replay --out "$stage" \
      --input "$run/in" --output "$run/out" --no-install ) > replay.log 2>&1
  rc=$?
  touch "$run/.replay_done"; wait $sampler
  hpy gpu --samples gpu_samples.txt --out gpu.json > /dev/null || true
fi
grep -E "shard 0:|submission.zip:|Elapsed|Maximum resident" replay.log | tail -n 8
[ $rc -eq 0 ] || { tail -n 20 replay.log; fail "replay exit $rc (replay.log)"; }
end

begin masks
mkdir masks && "$MPY" -B -m zipfile -e out/submission.zip masks || fail "unzip submission.zip"
[ "$(ls masks/*.tif | wc -l)" = "$nids" ] || fail "submission.zip holds $(ls masks/*.tif | wc -l) masks, expected $nids"
end

begin closed-labels
"$TPY" -B "$T/make_closed_labels.py" --manifest manifests/raw.csv --out "$run/labels-closed" > closed_labels.log 2>&1 \
  || { tail -n 5 closed_labels.log; fail "hole-filled labels (closed_labels.log)"; }
if [ "$mode" = test ]; then
  hpy closed-check --made labels-closed/manifest.csv --shipped "$P/data/val_closed/manifest.csv" --out closed_check.json \
    || fail "remade hole-filled labels differ from data/val_closed (closed_check.json)"
fi
end

for lab in raw closed; do
  begin score-$lab
  man=manifests/raw.csv; [ $lab = closed ] && man=labels-closed/manifest.csv
  w=$(hpy workers --preflight preflight.json --requested "$workers" --out "workers_$lab.json") || fail "memory check (workers_$lab.json)"
  hpy split --manifest "$man" --workers "$w" --dir "score/$lab" --metric "$METRIC" > /dev/null || fail "split"
  pids=()
  for wd in score/$lab/metric-*; do
    ( cd "$MR" && METRIC_DIR="$run/$wd" PYTHONPATH="$MR" PYTHONDONTWRITEBYTECODE=1 nice -n 10 "$run/$wd/venv/bin/python" -B \
        -m scrollsurf.evaluate --manifest "$run/$wd/manifest.csv" --predictions "$run/masks" --output "$run/$wd/scores.json" \
        --split val ) > "$wd/evaluate.log" 2>&1 &
    pids+=($!)
  done
  src=0; for p in "${pids[@]}"; do wait "$p" || src=1; done
  [ $src -eq 0 ] || { tail -n 3 score/$lab/metric-*/evaluate.log; fail "scorer failed (score/$lab/metric-*/evaluate.log)"; }
  hpy merge --manifest "$man" --dir "score/$lab" --labels $lab --out scores_$lab.json || fail "merge"
  end
done

begin finalize
rm -f "$run/.replay_done"
hpy finalize --run "$run" || fail "finalize"
begin seal   # last files written: the checksum lists (STATUS and run.log change afterwards and are not listed)
hpy seal --run "$run" || fail "seal"
( cd "$run" && sha256sum --quiet -c RESULTS.sha256 && { [ ! -s RESULTS_vm_only.sha256 ] || sha256sum --quiet -c RESULTS_vm_only.sha256; } ) \
  || fail "RESULTS.sha256 or RESULTS_vm_only.sha256 does not verify"
status complete
