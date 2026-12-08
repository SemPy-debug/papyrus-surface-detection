#!/usr/bin/env bash
# scripts/test_model.sh — one-command test of the deployed model on validation CTs:
#   1. inference with the deployed code path, nnunet_comparison/kaggle_sheet_inference.py as the Kaggle notebook runs
#      it (the choice's models, weights, tile step, mirroring, fusion and frozen post-processing): TIFF masks in
#      OUT/masks and OUT/submission.zip, checked as the notebook checks them
#   2. official v15 scores (scrollsurf.evaluate) against the original labels and against the hole-filled labels
#      (tools/make_closed_labels.py: 3x3x3 closing of the surface class, ignore voxels kept; compared with the
#      shipped set in CLOSED_MANIFEST when there is one)
#   3. review panels drawn from the same masks (tools/render_review.py --masks), with the scores and their checks
#   4. a per-volume table next to the expected scores (configs/expected_scores.csv) with a tolerance check
#
# Usage: scripts/test_model.sh [options] [ID ...]      no ID: every CT of the manifest (the 22 validation CTs)
#   --choice FILE   inference choice: final_choice.json (train/transition_ft.sh), a package recipe.json, a staged
#                   package folder or its vesuvius-sheet-assets.zip. Default: $TEST_CHOICE, configs/final_choice.json,
#                   $WORK_DIR/logs/compare192/final_choice.json, $WEIGHTS_DIR/kaggle/package1/vesuvius-sheet-assets.zip
#   --manifest CSV  CTs with their original labels (default $VAL_MANIFEST)
#   --images DIR    CTs without labels: predict every DIR/<id>.tif; no scores; panels show CT and prediction only
#   --out DIR       output folder (default <repo>/out); an earlier test_model.sh output there is replaced
#   --prob DIR      no network: post-process saved probabilities DIR/<id>.npy (sheet_predict or fuse_probs output)
#   --no-mirror     mirroring off: one network pass per tile instead of eight (all axis flips); when this changes
#                   the choice, the expected-score check is for information only
#   --mirror        mirroring on (same rule)
#   --expected CSV  expected scores (default configs/expected_scores.csv)
#   --tol T         allowed |v15 - expected| per volume and label version (default 0.001)
#   --workers N     scorer processes in parallel (default 1; each can need about 5 GB of memory)
#   --panels WHICH  hole-filled, raw, both or none (default both)
#   --no-score      masks and panels only
#   --rescore       recompute scores that are already in the scorer's receipt cache
#   --keep          keep the masks already in OUT (resume an interrupted run of the same configuration)
#   --allow-cpu     run the network on the CPU when no GPU is visible (very slow)
# Exit status: 0 = PASS, or nothing to compare against (NOT CHECKED, INFORMATIONAL, NOT SCORED); 1 = FAIL; 2 = usage
# or setup error; 3 = a step failed (see OUT/test_model.log).
set -euo pipefail
usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
choice=""; manifest=""; images=""; out=""; prob=""; mirror=keep; expected=""; tol=0.001; workers=1; panels=both
no_score=0; rescore=0; keep=0; allow_cpu=0; ids=()
need() { [ $# -ge 2 ] && [ -n "$2" ] || { echo "test_model.sh: $1 needs a value" >&2; exit 2; }; }
while [ $# -gt 0 ]; do
  case $1 in
    --choice) need "$@"; choice=$2; shift 2;;
    --manifest) need "$@"; manifest=$2; shift 2;;
    --images) need "$@"; images=$2; shift 2;;
    --out) need "$@"; out=$2; shift 2;;
    --prob) need "$@"; prob=$2; shift 2;;
    --no-mirror) mirror=off; shift;;
    --mirror) mirror=on; shift;;
    --expected) need "$@"; expected=$2; shift 2;;
    --tol) need "$@"; tol=$2; shift 2;;
    --workers) need "$@"; workers=$2; shift 2;;
    --panels) need "$@"; panels=$2; shift 2;;
    --no-score) no_score=1; shift;;
    --rescore) rescore=1; shift;;
    --keep) keep=1; shift;;
    --allow-cpu) allow_cpu=1; shift;;
    -h|--help) usage; exit 0;;
    --) shift; ids+=("$@"); break;;
    -*) echo "test_model.sh: unknown option $1 (see --help)" >&2; exit 2;;
    *) ids+=("$1"); shift;;
  esac
done
case $panels in hole-filled|raw|both|none) ;; *) echo "test_model.sh: --panels hole-filled|raw|both|none" >&2; exit 2;; esac
[ -n "$images" ] && [ -n "$manifest" ] && { echo "test_model.sh: give --manifest or --images, not both" >&2; exit 2; }
[[ $tol =~ ^[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$ ]] || { echo "test_model.sh: --tol needs a number" >&2; exit 2; }
[[ $workers =~ ^[1-9][0-9]*$ ]] || { echo "test_model.sh: --workers needs a positive integer" >&2; exit 2; }

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"
expected=${expected:-$REPO/configs/expected_scores.csv}
manifest=${manifest:-$VAL_MANIFEST}
if [ -z "$choice" ]; then
  choice=$(default_choice) || { echo "test_model.sh: no inference choice found; pass --choice FILE (docs/TESTING.md)" >&2; exit 2; }
fi
if [ $no_score = 0 ] && [ ! -x "$METRIC_DIR/venv/bin/python" ]; then
  echo "test_model.sh: official scorer not installed at $METRIC_DIR (tools/setup_metric.sh, METRIC_DIR in .env), or use --no-score" >&2
  exit 2
fi
if [ -z "$prob" ] && ! "$PY" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' 2> /dev/null; then
  if [ $allow_cpu = 1 ]; then echo "WARN: no CUDA GPU visible; the network runs on the CPU (slow)"; else
    echo "test_model.sh: no CUDA GPU visible to $PY (use a GPU machine, --prob DIR, or --allow-cpu)" >&2; exit 2; fi
fi

# output folder: only a folder this script wrote earlier (marker file) is cleaned and reused
out=${out:-$REPO/out}
mkdir -p "$out"; out=$(cd "$out" && pwd)
if [ -n "$(ls -A "$out")" ] && [ ! -f "$out/.test_model" ]; then
  echo "test_model.sh: $out is not empty and was not written by test_model.sh; choose another --out" >&2; exit 2
fi
rm -f "$out/plan.previous.json"
if [ $keep = 1 ]; then     # the kept masks must belong to the configuration of this run (checked after "plan")
  if [ -f "$out/plan.json" ]; then mv "$out/plan.json" "$out/plan.previous.json"
  elif [ -n "$(ls -A "$out/masks" 2> /dev/null)" ]; then
    echo "test_model.sh: --keep: $out has masks but no plan.json to check them against; run without --keep" >&2; exit 2
  fi
else
  rm -rf "$out/masks"
fi
rm -rf "$out/assets" "$out/input" "$out/manifests" "$out/labels-closed" "$out/panels" "$out/score-work" \
  "$out/submission.zip" "$out/inference.json" "$out/plan.json" "$out/timing.tsv" "$out/scores.csv" "$out/report.md" \
  "$out/summary.json" "$out"/scores_*.json "$out"/panel_scores_*.csv "$out/test_model.log"
touch "$out/.test_model"
exec > >(tee -a "$out/test_model.log") 2>&1
S_NAME=setup
fail_step() {   # a step that ended with an error: 2 stays a setup error, everything else is exit status 3
  echo "test_model.sh: stage $S_NAME failed (exit status $1); see $out/test_model.log" >&2
  [ "$1" -eq 2 ] && exit 2; exit 3
}
trap 'fail_step $?' ERR

timing=$out/timing.tsv; : > "$timing"; T0=$(date +%s)
stage() { S_NAME=$1; S_T=$(date +%s); echo; echo "== $(date +%H:%M:%S) $*"; }
done_stage() { printf "%s\t%s\n" "$S_NAME" "$(( $(date +%s) - S_T ))" >> "$timing"; }
field() { "$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"; }
rows() { [ -f "$1" ] && echo $(( $(wc -l < "$1") - 1 )) || echo 0; }

echo "test_model.sh $(date '+%Y-%m-%d %H:%M:%S %Z'): output in $out"
stage plan "inference choice"
"$PY" -B scripts/testkit.py plan --choice "$choice" --out "$out" --mirror "$mirror"
code=$(field "$out/plan.json" code)
if [ -f "$out/plan.previous.json" ]; then
  if ! "$PY" - "$out/plan.previous.json" "$out/plan.json" <<'PY'
import json, sys
a, b = (json.load(open(p))["fingerprint"] for p in sys.argv[1:3])
sys.exit(0 if a == b else 1)
PY
  then
    mv -f "$out/plan.previous.json" "$out/plan.json"     # the kept masks still belong to the earlier plan
    echo "--keep: the configuration changed; run without --keep" >&2; exit 2
  fi
  rm -f "$out/plan.previous.json"
fi
done_stage

stage inputs "CTs"
if [ -n "$images" ]; then
  "$PY" -B scripts/testkit.py inputs --out "$out" --images "$images" "${ids[@]}"
else
  "$PY" -B scripts/testkit.py inputs --out "$out" --manifest "$manifest" "${ids[@]}"
fi
n_lab=$(rows "$out/manifests/raw.csv"); n_unl=$(rows "$out/manifests/unlabelled.csv")
done_stage

closed_rc=0
if [ "$n_lab" -gt 0 ] && { [ $no_score = 0 ] || [ $panels = hole-filled ] || [ $panels = both ]; }; then
  stage labels "hole-filled labels (tools/make_closed_labels.py)"
  "$PY" -B tools/make_closed_labels.py --manifest "$out/manifests/raw.csv" --out "$out/labels-closed"
  "$PY" -B scripts/testkit.py closed-check --out "$out" --shipped "$CLOSED_MANIFEST" ||
    { closed_rc=$?; [ $closed_rc -eq 1 ] || fail_step $closed_rc; }      # 1 = the labels differ
  done_stage
fi

if [ -n "$prob" ]; then
  stage masks "masks from saved probabilities ($prob) with the choice's post-processing"
  PYTHONPATH="$code" "$PY" -B scripts/testkit.py masks --out "$out" --prob "$prob"
  done_stage
else
  stage inference "inference: nnunet_comparison.kaggle_sheet_inference (code from $(field "$out/plan.json" code_source))"
  ( cd "$out" && PYTHONPATH="$code" "$PY" -B -m nnunet_comparison.kaggle_sheet_inference --assets "$out/assets" \
      --manifest "$out/input/test.csv" --masks "$out/masks" --threads "${TEST_THREADS:-4}" )
  ( cd "$out" && PYTHONPATH="$code" "$PY" -B -m nnunet_comparison.kaggle_sheet_inference --archive \
      --manifest "$out/input/test.csv" --masks "$out/masks" --out "$out" )
  done_stage
fi

report_rc=0; panels_rc=0     # panels are a review aid: a failure is reported, the verdict stands
if [ "$n_lab" -gt 0 ] && [ $no_score = 0 ]; then
  stage scores "official v15 scores (scrollsurf.evaluate)"
  extra=(); [ $rescore = 1 ] && extra+=(--rescore)
  "$PY" -B scripts/testkit.py score --manifest "$out/labels-closed/manifest.csv" --masks "$out/masks" \
    --labels hole-filled --output "$out/scores_hole-filled.json" --metric-dir "$METRIC_DIR" --workers "$workers" "${extra[@]}"
  "$PY" -B scripts/testkit.py score --manifest "$out/manifests/raw.csv" --masks "$out/masks" \
    --labels raw --output "$out/scores_raw.json" --metric-dir "$METRIC_DIR" --workers "$workers" "${extra[@]}"
  done_stage
  stage report "per-volume table"
  "$PY" -B scripts/testkit.py report --out "$out" --expected "$expected" --tol "$tol" ||
    { report_rc=$?; [ $report_rc -eq 1 ] || fail_step $report_rc; }      # 1 = verdict FAIL
  done_stage
fi

if [ $panels != none ]; then
  stage panels "review panels from the masks (tools/render_review.py)"
  if ! grep -q -- '"--masks"' tools/render_review.py 2> /dev/null; then
    echo "panels skipped: this tools/render_review.py has no --masks option"
  else
    tag="test_model: deployed masks"
    if [ "$n_lab" -gt 0 ]; then
      for lab in hole-filled raw; do
        [ $panels = both ] || [ $panels = $lab ] || continue
        m=$out/manifests/raw.csv; [ $lab = hole-filled ] && m=$out/labels-closed/manifest.csv
        sc=(); [ -f "$out/panel_scores_$lab.csv" ] && sc=(--scores "$out/panel_scores_$lab.csv" --scores-labels $lab)
        "$PY" -B tools/render_review.py --manifest "$m" --masks "$out/masks" --labels $lab "${sc[@]}" \
          --out "$out/panels/$lab" --tag "$tag" || panels_rc=$?
      done
    fi
    if [ "$n_unl" -gt 0 ]; then
      "$PY" -B tools/render_review.py --manifest "$out/manifests/unlabelled.csv" --masks "$out/masks" --no-labels \
        --out "$out/panels/unlabelled" --tag "$tag" || panels_rc=$?
    fi
  fi
  done_stage
fi

verdict="NOT SCORED"; [ -f "$out/summary.json" ] && verdict=$(field "$out/summary.json" verdict)
[ $closed_rc -ne 0 ] && verdict="FAIL (the hole-filled labels differ from $CLOSED_MANIFEST)"
echo
echo "== test_model.sh: $verdict"
echo "   choice  $choice"
echo "   masks   $out/masks ($(ls "$out/masks" | grep -c '\.tif$') TIFF)$( [ -f "$out/submission.zip" ] && echo ", $out/submission.zip")"
[ -f "$out/report.md" ] && echo "   scores  $out/scores.csv, $out/report.md, $out/summary.json"
for d in hole-filled raw unlabelled; do [ -f "$out/panels/$d/index.html" ] && echo "   panels  $out/panels/$d/index.html"; done
[ $panels_rc -ne 0 ] && echo "   panels  FAILED (tools/render_review.py exit status $panels_rc; see $out/test_model.log)"
printf "   time   "; awk -F'\t' '{printf " %s %ss,", $1, $2}' "$timing"; echo " total $(( $(date +%s) - T0 ))s"
if [ $closed_rc -ne 0 ] || [ $report_rc -eq 1 ]; then exit 1; fi
exit 0
