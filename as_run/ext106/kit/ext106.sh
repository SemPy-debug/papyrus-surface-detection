#!/usr/bin/env bash
# ext106.sh LABEL [--workers N] [--attempt N] [--poll S]   report-only scoring of a frozen package on the 106 labelled
#                                                          organizer volumes (VM GPU replay + VM official scorer)
# ext106.sh LABEL --test [--workers N]                     the same code path on 2 non-sealed validation CTs, then the
#                                                          laptop official scorer on the same masks (tolerance 1e-6)
# ext106.sh LABEL --check [--test] [--attempt N]           read-only pre-check: F:, freeze gate, VM stage, seal, retry rule
# ext106.sh --pull VM_RUN_DIR                              re-attach: wait for a started run, pull it, verify its checksums
# ext106.sh LABEL --copy-stage                             copy the laptop stage ~/vesuvius-work/kaggle/stage-LABEL to the VM
#                                                          (kaggle-test/stage-LABEL; SHA-256 checked; for a package built with
#                                                          REPLAY_ON=laptop, which build_from_choice.sh does not copy)
# LABEL names a package staged on the VM at /root/vesuvius-work/kaggle-test/stage-LABEL/ (vm/build_from_choice.sh, or
# --copy-stage; the M7-only package: scratch/ext106/stage_m7only.sh). Run it detached, e.g.
#   setsid nohup ~/vesuvius-work/scratch/ext106/ext106.sh p1-1205 > ~/vesuvius-work/logs/ext106_p1-1205.out 2>&1 < /dev/null &
# Usage notes: scratch/ext106/README.md. What it does:
#  - F: must be mounted (<marker-file>) before anything is claimed, started or written, and again before the pulled results
#    are copied there;
#  - freeze gate (real mode, also with --attempt; checked here before any VM contact, and again by the VM runner before
#    it touches the organizer folder): no real run before the freeze (Sat 5 Dec 2026 13:00 CET, epoch 1796472000), and
#    only for a frozen package: LABEL listed in ~/vesuvius-work/scratch/ext106/frozen_packages.txt (the first word of a
#    line; '#' starts a comment) or EXT106_FROZEN=1 set on purpose. The run's kit records the gate (kit/frozen_gate.txt).
#    --check prints the gate and still exits 0 (its last line says when a real run would be refused now); --test (2
#    non-sealed validation CTs) is allowed at any time;
#  - seal: refuses a LABEL that already has /root/vesuvius-work/ext106/LABEL (atomic mkdir claim on the VM) or
#    <project-drive>/runs/ext106/LABEL, and any dry*/test*/rehears* label in real mode (also with --check);
#  - technical retry: --attempt 2 (folder LABEL.attempt2; --attempt 3 follows attempt 2), allowed only if the earlier
#    attempt failed and no process of it is alive (RUN/PID: runner pid, boot id, start time, session). An earlier attempt
#    that still says "running" with no live process and no file change for 10 min is marked failed first; one that is
#    alive is refused (re-attach with --pull instead). The failed attempt stays on record;
#  - each run gets its own kit copy in RUN/kit (nothing shared between concurrent runs; the run state and the pull
#    exclusions come from that copy's helper, so a later kit edit cannot break a started run); the VM job runs
#    detached, so a dropped connection does not stop it; the wait loop marks the run failed when its VM process is gone
#    (killed, OOM, reboot) and nothing changed for 10 min;
#  - records the package identity, the data identity (all 212 files verified against sha256sums.txt), times per stage,
#    GPU memory, the scorer count (capped by free memory) and an ETA from the real shapes;
#  - results: VM /root/vesuvius-work/ext106/LABEL/, pulled to <project-drive>/runs/ext106/LABEL/ (without the input
#    links, the unpacked masks, the label TIFFs and the scorer links); RESULTS.sha256 (relative paths) is verified on the
#    VM and again on the laptop copy (`cd <folder> && sha256sum -c RESULTS.sha256`).
# --test: 2 validation CTs (2770853879, 2544642863) into ext106-dry/LABEL-<UTC stamp> (VM) and runs/ext106-dry/ (laptop),
#   then the laptop rescoring under logs/score.lock and a per-volume comparison. No seal in test mode.
# EXT106_REHEARSE_OUT=<an earlier replay's out/ folder> (with --test only): rehearse the later stages without the GPU.
# Label value 2 = ignore: the scorer sets those voxels to background in both prediction and label before all three
# components (topometrics.leaderboard, ignore_label=2).
# Every python call runs with PYTHONDONTWRITEBYTECODE=1 (and -B): no bytecode is written, in particular not into
# <project-drive> (tools/env.sh policy).
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
K=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)       # this kit
W=$HOME/vesuvius-work; FR=$W/final-repo; FPROJ=<project-drive>
V=root@<vm-host>; E=$W/vmssh; P=/root/vesuvius-work; FMOUNT=<drive-mount>
RUNS=$FPROJ/runs; TMPD=$W/tmp; STAGES=$W/kaggle; LDATA=$W/data; LOCK=$W/logs/score.lock
LROOT=$FPROJ; LPY=$FPROJ/work/metric/venv/bin/python
FREEZE=1796472000                                   # Sat 5 Dec 2026 13:00 CET (date -d '2026-12-05 12:00 UTC' +%s)
FROZEN_FILE=$W/scratch/ext106/frozen_packages.txt   # the frozen packages: LABEL = first word of a line, '#' = comment
if [ -n "${EXT106_SANDBOX:-}" ]; then   # tests only: a local stand-in for the VM and all result folders
  SB=$EXT106_SANDBOX; V=sandbox; E=$SB/fake_ssh; P=$SB/vm; RUNS=$SB/runs; TMPD=$SB/tmp; STAGES=$SB/stages
  LDATA=$SB/data; LOCK=$SB/score.lock; LROOT=$SB/laptop-root; LPY=$LROOT/work/metric/venv/bin/python
  FREEZE=${EXT106_FREEZE_EPOCH:-$FREEZE}; FROZEN_FILE=$SB/frozen_packages.txt   # the freeze override: sandbox only
  echo "ext106: SANDBOX $SB (test harness; no VM, no F: result folders)"
fi
FMOUNT=${EXT106_FMOUNT:-$FMOUNT}; DEAD_AFTER=${EXT106_DEAD_AFTER:-600}
TEST_IDS="2770853879 2544642863"
vm() { timeout "${TO:-600}" "$E" $V "$@" < /dev/null; }
vmstate() {   # state of a VM run folder, from that run's own kit helper when it has one (else this kit's, piped over)
  timeout 120 "$E" $V "if [ -s $1/kit/ext106_helper.py ]; then python3 -B $1/kit/ext106_helper.py state --run $1 --dead-after $DEAD_AFTER ${2:-} < /dev/null; else python3 -B - state --run $1 --dead-after $DEAD_AFTER ${2:-}; fi" < "$K/ext106_helper.py"
}
die() { echo "ext106: $*" >&2; exit 1; }
refuse() { if [ "$check" = 1 ]; then echo "CHECK FAIL: $*"; exit 1; fi; die "REFUSED: $*"; }
rm_child() {   # rm_child PARENT PATH: removes PATH only if it is a direct child of PARENT
  if [ -n "$1" ] && [ -n "$2" ] && [ "$(dirname -- "$2")" = "$1" ] && [ "$(basename -- "$2")" != . ]; then rm -rf -- "$2"
  else echo "ext106: not removed (not directly under $1): $2" >&2; fi
}
need() { [ "$2" -ge 2 ] || die "$1 needs a value"; }
[[ $DEAD_AFTER =~ ^[0-9]+$ ]] || die "EXT106_DEAD_AFTER must be a number of seconds"
[[ $FREEZE =~ ^[0-9]+$ ]] || die "EXT106_FREEZE_EPOCH must be a number of seconds since 1970"

label=""; mode=real; workers=4; attempt=1; poll=""; pull=""; check=0; copystage=0
while [ $# -gt 0 ]; do
  case $1 in
    --test) mode=test; shift;;
    --workers) need "$1" $#; workers=$2; shift 2;;
    --attempt) need "$1" $#; attempt=$2; shift 2;;
    --poll) need "$1" $#; poll=$2; shift 2;;
    --pull) need "$1" $#; pull=$2; shift 2;;
    --check) check=1; shift;;
    --copy-stage) copystage=1; shift;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0;;
    -*) die "unknown option $1";;
    *) [ -z "$label" ] || die "one LABEL only (got $label and $1)"; label=$1; shift;;
  esac
done
[[ $workers =~ ^[1-8]$ ]] || die "--workers 1..8"
[[ $attempt =~ ^[1-9]$ ]] || die "--attempt 1..9"
[ -z "$poll" ] || { [[ $poll =~ ^[0-9]+$ ]] && [ "$poll" -ge 5 ] && [ "$poll" -le 3600 ]; } || die "--poll 5..3600 (seconds)"
[ -z "$label" ] || [[ $label =~ ^[A-Za-z0-9._-]+$ ]] || die "bad label $label"

copy_stage() {   # laptop stage -> VM kaggle-test/stage-LABEL (via .part, then mv); refuses another package under that label
  local src=$STAGES/stage-$label dst=$P/kaggle-test/stage-$label f a n h vs
  for f in dataset/vesuvius-sheet-assets.zip kernel/papyrus-surface-detection.ipynb handoff.json; do
    [ -s "$src/$f" ] || die "no complete laptop stage at $src ($f missing)"
  done
  read -r a n < <(python3 -B -c 'import json,sys; h=json.load(open(sys.argv[1])); print(h["archive_sha256"], h["notebook_sha256"])' \
    "$src/handoff.json") || die "cannot read $src/handoff.json"
  # an M7-only package (label m7only*, or every model of the recipe is the public checkpoint) must describe itself as
  # that checkpoint, credited to the 1st-place team (stage_m7only.sh's check); the superseded stage-m7only-1204 fails it
  if [[ $label == m7only* ]] || python3 -B -c "$M7ONLY_PY" "$src/handoff.json"; then
    python3 -B "$K/build_m7only.py" --repo "$FPROJ" --check-stage "$src" \
      || die "REFUSED: $src is not a correctly described M7-only package (build_m7only.py --check-stage above); nothing copied"
  fi
  [ "$(sha256sum "$src/dataset/vesuvius-sheet-assets.zip" | cut -d' ' -f1)" = "$a" ] || die "laptop archive != handoff.json in $src"
  [ "$(sha256sum "$src/kernel/papyrus-surface-detection.ipynb" | cut -d' ' -f1)" = "$n" ] || die "laptop notebook != handoff.json in $src"
  h=$(sha256sum "$src/handoff.json" | cut -d' ' -f1)
  local list="dataset/vesuvius-sheet-assets.zip kernel/papyrus-surface-detection.ipynb handoff.json"
  vs=$(TO=300 vm "if [ -e $dst ]; then cd $dst && sha256sum $list 2>/dev/null | cut -d' ' -f1 | tr '\n' ' '; echo; else echo none; fi") \
    || die "ssh to the VM failed"
  if [ "$vs" = "$a $n $h " ]; then echo "VM stage $dst already present, identical to $src (archive sha256 $a)"; return 0; fi
  [ "$vs" = none ] || die "REFUSED: $dst exists on the VM with another (or an incomplete) package; choose another label"
  TO=60 vm "test -s $P/kaggle-test/stage_private_sheet.py" \
    || die "the VM lacks $P/kaggle-test/stage_private_sheet.py (vm/build_from_choice.sh copies it); nothing copied"
  echo "copying $src to the VM ($(du -sh "$src" | cut -f1)) ..."
  timeout 3600 rsync -rt -e "$E" "$src/" "$V:$dst.part/" < /dev/null || die "copy failed (partial copy $dst.part on the VM; rerun to resume)"
  vs=$(TO=300 vm "cd $dst.part && sha256sum $list | cut -d' ' -f1 | tr '\n' ' '") || die "cannot hash the VM copy $dst.part"
  [ "$vs" = "$a $n $h " ] || die "the VM copy $dst.part differs from $src"
  TO=60 vm "test ! -e $dst && mv $dst.part $dst" || die "cannot move $dst.part to $dst"
  echo "copied to the VM: $dst (archive sha256 $a; notebook and handoff.json identical)"
}

# exit 0 when every model of the handoff.json recipe (argv[1]) is the public M7 checkpoint (as pkg_policy.py classifies it)
M7ONLY_PY='import json, re, sys
ms = json.load(open(sys.argv[1])).get("recipe", {}).get("models") or []
pub = lambda m: m.get("source_sha256") == "17465b77591b794638e671f1a9f79c4cf1e79821f302e6fc235e3725e5da7d7e" or bool(
    re.fullmatch(r"nnUNetTrainer_\d+epochs", str(m.get("trained_with", ""))))
sys.exit(0 if ms and all(pub(m) for m in ms) else 1)'

gate() {   # freeze gate of a real run: sets gate_why (empty: a real run may start now) and gate_src (why LABEL counts as frozen)
  local now line=""
  now=$(date +%s); gate_why=""; gate_src=""
  [ "$now" -ge "$FREEZE" ] || gate_why="before the freeze (Sat 5 Dec 13:00 CET; $(( (FREEZE - now + 59) / 60 )) min from now)"
  if [ -f "$FROZEN_FILE" ]; then
    line=$(sed 's/#.*//' "$FROZEN_FILE" | awk -v l="$label" '$1 == l { print; exit }') || line=""
  fi
  if [ -n "$line" ]; then
    gate_src="listed in $FROZEN_FILE (sha256 $(sha256sum "$FROZEN_FILE" | cut -c1-16)): $(printf '%s' "$line" | tr -s '[:space:]' ' ')"
  elif [ "${EXT106_FROZEN:-}" = 1 ]; then
    gate_src="EXT106_FROZEN=1 (set by the operator; $label is not listed in $FROZEN_FILE)"
  else
    gate_why="${gate_why:+$gate_why; }$label is not a frozen package (not listed in $FROZEN_FILE; EXT106_FROZEN=1 not set)"
  fi
}

write_gate() {   # the gate record that the VM runner requires before it reads the organizer folder
  { echo "label: $label"
    echo "freeze_epoch: $FREEZE ($(date -d "@$FREEZE" '+%F %T %Z'))"
    echo "driver_clock: $(date +%s) ($(date '+%F %T %Z'))"
    echo "frozen: $gate_src"; } > "$1"
}

retry_check() {   # sets prev (and mark_prev); refuses unless the earlier attempt failed (or is dead) and nothing of it runs
  local out st lv age
  prev=$P/ext106/$label; [ "$attempt" -gt 2 ] && prev=$P/ext106/$label.attempt$((attempt - 1))
  out=$(vmstate "$prev") || die "ssh to the VM failed"
  st=$(sed -n 1p <<< "$out"); lv=$(sed -n 3p <<< "$out"); age=$(sed -E 's/^[a-z]+ age=(-?[0-9]+).*/\1/' <<< "$lv")
  case $st in
    missing) refuse "--attempt $attempt needs the earlier attempt $prev";;
    complete*) refuse "$prev is complete (one report per label)";;
  esac
  case $lv in alive*) refuse "$prev is still running ($st; $lv); re-attach with: ext106.sh --pull $prev";; esac
  case $st in
    failed*) echo "retry of $prev (status: $st; no live process)";;
    *) [[ $age =~ ^[0-9]+$ ]] && [ "$age" -ge "$DEAD_AFTER" ] \
         || refuse "$prev says '$st' with no live process, but a file changed ${age}s ago; wait $((DEAD_AFTER / 60)) min, or re-attach: ext106.sh --pull $prev"
       mark_prev=1
       echo "retry of $prev (status: $st; no live process and no change for $((age / 60)) min: it is marked failed before the retry)";;
  esac
}

if [ $copystage = 1 ]; then
  [ -n "$label" ] && [ -z "$pull" ] && [ $check = 0 ] && [ $mode = real ] && [ "$attempt" = 1 ] || die "usage: ext106.sh LABEL --copy-stage"
  copy_stage; exit 0
fi

# F: holds the results: verify it before anything is claimed, started or written (<marker-file>)
if ! { mountpoint -q "$FMOUNT" 2>/dev/null && [ -f "$FPROJ/<marker-file>" ] && [ -d "$RUNS" ]; }; then
  msg="F: is not available ($FMOUNT not mounted, or $FPROJ/<marker-file> or $RUNS missing): nothing claimed, started or written"
  [ $check = 1 ] && { echo "CHECK FAIL: $msg"; exit 1; }; die "$msg"
fi

if [ -n "$pull" ]; then
  [ -z "$label" ] && [ $check = 0 ] && [ "$attempt" = 1 ] || die "usage: ext106.sh --pull VM_RUN_DIR"
  run=${pull%/}; name=$(basename "$run"); parent=$(dirname "$run")
  [[ $name =~ ^[A-Za-z0-9._-]+$ ]] || die "bad run folder $run"
  case $parent in "$P/ext106-dry") mode=test; dest=$RUNS/ext106-dry/$name;; "$P/ext106") mode=real; dest=$RUNS/ext106/$name;;
    *) die "--pull needs a run folder directly under $P/ext106 or $P/ext106-dry";; esac
  label=$(TO=60 vm "python3 -B -c 'import json; print(json.load(open(\"$run/meta.json\"))[\"label\"])'") || die "no meta.json in $run"
  echo "ext106: re-attached to $run ($mode, label $label) -> $dest"
else
  [ -n "$label" ] || die "usage: ext106.sh LABEL [--test] [--check] [--workers N] [--attempt N]   (ext106.sh --help)"
  if [ $mode = real ]; then
    case $label in dry*|test*|rehears*) refuse "a dry/test package ($label) is never scored on the 106 volumes (use --test)";; esac
    [ -z "${EXT106_REHEARSE_OUT:-}" ] || refuse "EXT106_REHEARSE_OUT is for --test only"
    gate   # local: nothing reaches the VM when a real run is refused here
    echo "gate: freeze $(date -d "@$FREEZE" '+%a %d %b %Y %H:%M %Z'): $([ "$(date +%s)" -ge "$FREEZE" ] && echo passed || echo NOT YET)"
    echo "gate: frozen package: ${gate_src:-NOT MET (not listed in $FROZEN_FILE; EXT106_FROZEN=1 not set)}"
    if [ -n "$gate_why" ] && [ $check = 0 ]; then
      die "REFUSED: a real run reads the sealed organizer volumes: $gate_why. Nothing claimed or started (--check and --test are allowed)"
    fi
  elif [ "$attempt" -gt 1 ]; then die "--attempt is for real runs only"; fi
  r=$(TO=60 vm "cd $P/kaggle-test/stage-$label 2>/dev/null && test -s dataset/vesuvius-sheet-assets.zip && test -s kernel/papyrus-surface-detection.ipynb && test -s handoff.json && echo yes || echo no") \
    || die "ssh to the VM failed"
  [ "$r" = yes ] || refuse "no complete staged package on the VM at $P/kaggle-test/stage-$label (archive, notebook, handoff.json; vm/build_from_choice.sh, or: ext106.sh $label --copy-stage)"
  if [ $mode = real ]; then
    name=$label; [ "$attempt" -gt 1 ] && name=$label.attempt$attempt
    run=$P/ext106/$name; dest=$RUNS/ext106/$name; prev=""; mark_prev=""
    [ -e "$dest" ] && refuse "$dest exists (one report per label)"
    [ "$attempt" -gt 1 ] && retry_check
    r=$(TO=60 vm "if [ -e $run ]; then echo exists; else echo free; fi") || die "ssh to the VM failed"
    [ "$r" = free ] || refuse "$run exists on the VM (one report per label)"
    if [ $check = 1 ]; then
      what="${mark_prev:+mark $prev failed, }claim $run, run the 106 volumes, pull to $dest"
      if [ -n "$gate_why" ]; then echo "CHECK OK (nothing claimed or started) BUT A REAL RUN IS REFUSED NOW ($gate_why): once the gate opens it would $what"
      else echo "CHECK OK (nothing claimed or started): would $what"; fi
      exit 0
    fi
    if [ -n "$mark_prev" ]; then
      out=$(vmstate "$prev" --mark-dead) || die "ssh to the VM failed"
      case $(sed -n 1p <<< "$out") in failed*) echo "marked: $prev: $(sed -n 1p <<< "$out")";; *) refuse "$prev could not be marked failed ($(sed -n 1p <<< "$out"))";; esac
    fi
    r=$(TO=60 vm "mkdir -p $P/ext106 && mkdir $run && echo claimed" 2>/dev/null) || true
    [ "$r" = claimed ] || refuse "$run exists on the VM (one report per label), or the VM is unreachable"
  else
    if [ $check = 1 ]; then echo "CHECK OK (test mode; nothing started): would run 2 validation CTs into $P/ext106-dry/$label-<UTC stamp>"; exit 0; fi
    name=$label-$(date -u +%Y%m%d-%H%M%S); run=$P/ext106-dry/$name; dest=$RUNS/ext106-dry/$name
    r=$(TO=60 vm "mkdir -p $P/ext106-dry && mkdir $run && echo claimed" 2>/dev/null) || true
    [ "$r" = claimed ] || die "cannot create $run on the VM"
  fi
  echo "ext106 $mode run $name: VM $run -> $dest"
  start_failed() {   # the claimed folder is marked failed, so a retry (--attempt N+1) is allowed at once
    TO=60 vm "echo 'failed start: $1' > $run/STATUS" || true
    die "$1; $run marked failed${2:+ ($2)}"
  }
  # this run's own kit (copied into RUN/kit; their SHA-256 go into record.json); the metric adapter is the final repository's
  mkdir -p "$TMPD"; kit=$(mktemp -d "$TMPD/ext106-kit.XXXXXX")
  { mkdir -p "$kit/metric_root/scrollsurf" "$kit/metric_root/tools" \
    && cp "$K/ext106_vm.sh" "$K/ext106_helper.py" "$FR/tools/make_closed_labels.py" "$kit/" \
    && cp "$FR/scrollsurf/__init__.py" "$FR/scrollsurf/data.py" "$FR/scrollsurf/evaluate.py" "$kit/metric_root/scrollsurf/" \
    && cp "$FR/tools/setup_metric_v15.sha256" "$kit/metric_root/tools/" \
    && { [ $mode != real ] || write_gate "$kit/frozen_gate.txt"; } \
    && timeout 300 rsync -rc -e "$E" "$kit/" "$V:$run/kit/" < /dev/null; } || { rm_child "$TMPD" "$kit"; start_failed "kit copy failed"; }
  rm_child "$TMPD" "$kit"
  lh=$STAGES/stage-$label/handoff.json
  if [ -s "$lh" ]; then timeout 120 rsync -t -e "$E" "$lh" "$V:$run/laptop_handoff.json" < /dev/null || start_failed "handoff copy failed"
  else echo "note: no laptop stage $STAGES/stage-$label (package identity is checked against handoff.json only)"; fi
  rh=""; [ -z "${EXT106_REHEARSE_OUT:-}" ] || rh="EXT106_REHEARSE_OUT=$EXT106_REHEARSE_OUT"
  vmenv=""; [ "$P" = /root/vesuvius-work ] || vmenv="EXT106_VMROOT=$P"
  r=$(TO=60 vm "$vmenv $rh setsid nohup bash $run/kit/ext106_vm.sh $mode $label $run $workers $attempt > $run/run.log 2>&1 < /dev/null & echo started") || true
  [ "$r" = started ] || start_failed "VM start failed"
fi
if [ -z "$poll" ]; then if [ $mode = test ]; then poll=15; else poll=60; fi; fi

# wait (the VM job does not depend on this connection; re-attach with --pull). A run whose VM process is gone and
# whose folder has not changed for DEAD_AFTER seconds is marked failed on the VM by the helper (state --mark-dead).
t0=$(date +%s); last=""; warned=""
while :; do
  if out=$(vmstate "$run" --mark-dead 2>/dev/null); then
    st=$(sed -n 1p <<< "$out"); prog=$(sed -n 2p <<< "$out"); lv=$(sed -n 3p <<< "$out")
  else st="(ssh error; retrying)"; prog=""; lv=""; fi
  line="$st${prog:+ ($prog)}"
  [ "$line" != "$last" ] && { echo "$(date +%H:%M:%S) $line"; last=$line; }
  case $st in complete*|failed*) break;; esac
  age=$(sed -E 's/^[a-z]+ age=(-?[0-9]+).*/\1/' <<< "$lv")
  case $lv in
    ""|alive*) warned="";;
    *) if [ -z "$warned" ] && [[ $age =~ ^[0-9]+$ ]] && [ "$age" -ge 60 ]; then
         echo "$(date +%H:%M:%S) WARNING: no live VM process for this run ($lv); marked failed after $((DEAD_AFTER / 60)) min without change"
         warned=1
       fi;;
  esac
  [ $(( $(date +%s) - t0 )) -lt 64800 ] || die "gave up waiting after 18 h; re-attach: ext106.sh --pull $run"
  sleep "$poll"
done

# pull (no input links, unpacked masks, label TIFFs or scorer links) to the Linux disk first, then a local copy to F:.
# The exclusions come from the run's own kit helper (the copy that wrote RESULTS.sha256), so they match the files that
# RESULTS.sha256 lists even if this kit changed since the start; a run folder without a kit copy uses this kit's helper.
# Transfer: rsync over the Windows ssh client loses data when the pipe into rsync fills ("write failed 11: Resource
# temporarily unavailable", then "protocol incompatibility"): straight onto F:, and on 5 Dec (p1all-1205) also onto the
# Linux disk. So the VM selects the files with rsync's own filter (a dry run with the same exclusions, i.e. the set the
# rsync pull copied), packs them into one tar on the VM, and the laptop downloads that tar with Windows scp.exe to a
# Windows path (vm/vm_get.sh, the route of scratch/pull_vm_prob.sh) and compares its SHA-256 with the VM's before unpacking.
mapfile -t excl < <(TO=60 vm "test -s $run/kit/ext106_helper.py && python3 -B $run/kit/ext106_helper.py pull-excludes" 2>/dev/null || true)
xsrc="the run's own kit ($run/kit/ext106_helper.py)"
if [ ${#excl[@]} -eq 0 ]; then
  mapfile -t excl < <(python3 -B "$K/ext106_helper.py" pull-excludes); xsrc="this kit's helper (no kit copy in $run)"
fi
[ ${#excl[@]} -gt 0 ] || die "no pull exclusions (helper failed)"
for x in "${excl[@]}"; do [[ $x == --exclude=?* ]] || die "unexpected pull exclusion '$x' from $xsrc"; done
echo "pull exclusions from $xsrc"
case $name in .|..) die "bad run folder name $name";; esac
mkdir -p "$TMPD/ext106-pull"; stg=$TMPD/ext106-pull/$name; plog=$TMPD/ext106-pull/$name.log
if [ -e "$stg" ]; then rm_child "$TMPD/ext106-pull" "$stg"; fi; mkdir -p "$stg"; rm -f -- "$stg.tar"
vt=$P/tmp/ext106-pull-$name.tar; xq=$(printf '%q ' "${excl[@]}")
vsum=$(TO=1800 vm "set -euo pipefail; mkdir -p $P/tmp; cd $run; rm -f -- $vt $vt.list; rsync -rtn --out-format='F:%n' $xq ./ $P/tmp/ext106-pull-$name.none/ | sed -n 's/^F://p' > $vt.list; test -s $vt.list; tar --no-recursion -cf $vt -T $vt.list; echo \$(sha256sum < $vt | cut -d' ' -f1) \$(wc -l < $vt.list)" 2> "$plog") \
  || { tail -n 5 "$plog"; die "packing the pull on the VM failed ($plog)"; }
read -r vsha vn <<< "$vsum" || true
[[ ${vsha:-} =~ ^[0-9a-f]{64}$ ]] || die "packing the pull on the VM gave no checksum ('$vsum'; $plog)"
if [ -n "${EXT106_SANDBOX:-}" ]; then   # tests: the fake VM is local
  timeout 1800 "$E" $V "cat $vt" > "$stg.tar" 2>> "$plog" < /dev/null || { tail -n 5 "$plog"; die "pull download failed ($plog)"; }
else   # Windows scp.exe straight to a Windows path (vm/vm_get.sh, as scratch/pull_vm_prob.sh), then onto the Linux disk
  ftmp=$FPROJ/.cache/ext106-pull; mkdir -p "$ftmp"; rm -f -- "$ftmp/$(basename "$vt")"
  timeout 1800 "$W/vm/vm_get.sh" "$vt" "$ftmp" >> "$plog" 2>&1 || { tail -n 5 "$plog"; die "pull download failed ($plog)"; }
  mv -f -- "$ftmp/$(basename "$vt")" "$stg.tar" || die "cannot move the downloaded tar to $stg.tar"
fi
lsha=$(sha256sum < "$stg.tar" | cut -d' ' -f1)
[ "$lsha" = "$vsha" ] || die "pull download corrupt: SHA-256 $lsha on the laptop, $vsha on the VM ($stg.tar kept; retry: ext106.sh --pull $run)"
tar -C "$stg" -xf "$stg.tar" 2>> "$plog" || die "unpacking the pull failed ($plog)"
echo "pulled $vn entries in one tar ($(du -sh --apparent-size "$stg.tar" | cut -f1); SHA-256 equal on the VM and the laptop)"
rm -f -- "$stg.tar"; TO=60 vm "rm -f -- $vt $vt.list" || echo "note: the VM pull files were not removed ($vt, $vt.list)"
if ! { mountpoint -q "$FMOUNT" 2>/dev/null && [ -f "$FPROJ/<marker-file>" ] && [ -d "$RUNS" ]; }; then   # hours after the start
  die "F: is not available now ($FMOUNT not mounted, or $FPROJ/<marker-file> or $RUNS missing): nothing written to F:; the pulled copy is kept in $stg (when F: is back: mkdir -p $dest && rsync -rt $stg/ $dest/ && cd $dest && sha256sum -c RESULTS.sha256)"
fi
mkdir -p "$dest" && rsync -rt "$stg/" "$dest/" || die "copy to $dest failed (pulled copy kept in $stg)"
if [ -s "$dest/RESULTS.sha256" ]; then
  ( cd "$dest" && sha256sum --quiet -c RESULTS.sha256 ) > "$plog.verify" 2>&1 \
    || { tail -n 20 "$plog.verify"; die "RESULTS.sha256 does not verify in $dest (pulled copy kept in $stg)"; }
  nf=$(wc -l < "$dest/RESULTS.sha256")
  echo "$(date '+%Y-%m-%d %H:%M:%S %Z') laptop copy: sha256sum -c RESULTS.sha256 OK ($nf files)" > "$dest/laptop_verify.txt"
  echo "RESULTS.sha256 verified on the laptop copy: $nf files"
else
  echo "note: no RESULTS.sha256 in $dest (the run did not complete)"
fi
rm_child "$TMPD/ext106-pull" "$stg"; rm -f -- "$plog" "$plog.verify"
echo "pulled to $dest"
case $st in failed*) tail -n 30 "$dest/run.log"; die "VM run $st";; esac
cat "$dest/SUMMARY.txt"

cmpfail=0
if [ $mode = test ]; then   # same masks, laptop official scorer, per-volume equality
  lc=$dest/laptop-check; if [ -e "$lc" ]; then rm_child "$dest" "$lc"; fi; mkdir -p "$lc/masks"
  python3 -B -m zipfile -e "$dest/out/submission.zip" "$lc/masks"
  for lab in raw closed; do
    src=$LDATA/val_all/manifest.csv; [ $lab = closed ] && src=$LDATA/val_closed/manifest.csv
    { head -n 1 "$src"; for i in $TEST_IDS; do grep "^$i," "$src"; done; } > "$lc/$lab.csv"
    ( cd "$LROOT" && flock -w 3600 "$LOCK" env PYTHONPATH="$LROOT" PYTHONDONTWRITEBYTECODE=1 nice -n 5 "$LPY" -B \
        -m scrollsurf.evaluate --manifest "$lc/$lab.csv" --predictions "$lc/masks" --output "$lc/laptop_$lab.json" --split val --no-cache ) \
      > "$lc/laptop_$lab.log" 2>&1 || { tail -n 5 "$lc/laptop_$lab.log"; die "laptop scoring ($lab) failed"; }
    echo "-- $lab labels: VM vs laptop official scores"
    python3 -B "$K/ext106_helper.py" compare --vm "$dest/scores_$lab.json" --laptop "$lc/laptop_$lab.json" --tol 1e-6 \
      | tee "$lc/compare_$lab.txt" || { echo "COMPARE $lab FAILED"; cmpfail=1; }
  done
fi
echo "ext106 $mode run $name finished: $dest"
[ $cmpfail = 0 ] || die "VM and laptop scores differ (laptop-check/compare_*.txt)"
