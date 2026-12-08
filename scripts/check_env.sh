#!/usr/bin/env bash
# scripts/check_env.sh — can this machine run scripts/test_model.sh? Read-only checks (scratch files only in $TMPDIR):
#   1. layout: repository, .env, work folder, free disk space and memory, CPUs, GPU load
#   2. inference environment: Python, torch, CUDA, GPUs, nnU-Net 2.8.1, the trainer registration, panel libraries,
#      installed versions against requirements.txt
#   3. official v15 scorer in METRIC_DIR: pinned v15 resources, unchanged metric sources, the native extension,
#      a 64^3 smoke test, versions against requirements-metric.txt
#   4. validation data: VAL_MANIFEST and its files, agreement with configs/splits/split.csv, hole-filled labels
#   5. weights and inference choice: SHA-256 of the files under WEIGHTS_DIR against weights/SHA256SUMS; the choice
#      test_model.sh would use, its model folders and checkpoints, and whether their hashes are listed
# Usage: scripts/check_env.sh [--choice FILE]
# Exit status 1 if a check failed ([FAIL] lines); [WARN] lines point at something to look at but do not fail.
set -uo pipefail
choice=""
while [ $# -gt 0 ]; do
  case $1 in
    --choice) choice=${2:?--choice needs a file}; shift 2;;
    -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    *) echo "check_env.sh: unknown argument $1 (see --help)" >&2; exit 2;;
  esac
done
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO" || exit 2
log=$(mktemp "${TMPDIR:-/tmp}/check_env.XXXXXX")
trap 'rm -f "$log"' EXIT
section() { echo; echo "== $*"; }
say() { echo "$*" | tee -a "$log"; }
run() { "$@" 2>&1 | tee -a "$log"; return "${PIPESTATUS[0]}"; }

section "1. layout"
say "[ OK ] repository $REPO"
if [ -f "$REPO/.env" ]; then say "[ OK ] settings from $REPO/.env"; else
  say "[WARN] no $REPO/.env: the defaults of tools/env.sh apply (cp env.example .env, then edit)"; fi
if [ -d "$WORK_DIR" ]; then
  say "[ OK ] WORK_DIR $WORK_DIR ($(df -h --output=avail "$WORK_DIR" | tail -1 | tr -d ' ') free)"
else say "[FAIL] WORK_DIR $WORK_DIR does not exist"; fi
avail=$(awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo)
total=$(awk '/MemTotal/{printf "%.1f", $2/1048576}' /proc/meminfo)
if awk -v a="$avail" 'BEGIN{exit !(a < 8)}'; then
  say "[WARN] memory: $avail of $total GiB available; scoring one 320^3 CT can take about 5 GiB (use --workers 1)"
else say "[ OK ] memory: $avail of $total GiB available; $(nproc) CPUs"; fi
if command -v nvidia-smi > /dev/null; then
  while IFS=, read -r name driver used memtotal util; do
    util=${util// /}; util=${util%\%}
    if [ "${util:-0}" -gt 50 ] 2>/dev/null; then
      say "[WARN] GPU busy: $name, driver $driver, $used of $memtotal used, utilisation $util% (another job is running)"
    else say "[ OK ] GPU: $name, driver $driver, $used of $memtotal used, utilisation $util%"; fi
  done < <(nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu --format=csv,noheader |
           sed 's/, */,/g')
else say "[WARN] nvidia-smi not found: no NVIDIA GPU driver (inference needs a GPU)"; fi

section "2. inference environment ($PY)"
run "$PY" -B scripts/testkit.py env || true

section "3. official v15 scorer (METRIC_DIR=$METRIC_DIR)"
if [ -x "$METRIC_DIR/venv/bin/python" ]; then
  run env METRIC_DIR="$METRIC_DIR" PYTHONPATH="$REPO" "$METRIC_DIR/venv/bin/python" -B scripts/testkit.py metric || true
else
  say "[FAIL] official scorer not installed at $METRIC_DIR (run tools/setup_metric.sh, or set METRIC_DIR in .env)"
fi

section "4. validation data"
run "$PY" -B scripts/testkit.py data --manifest "$VAL_MANIFEST" --closed "$CLOSED_MANIFEST" || true

section "5. weights and inference choice"
run "$PY" -B scripts/testkit.py sums --file "$WEIGHTS_DIR/SHA256SUMS" --base "$WEIGHTS_DIR" || true
if [ -z "$choice" ]; then choice=$(default_choice) || choice=""; fi
if [ -z "$choice" ]; then
  say "[WARN] no inference choice found (TEST_CHOICE, configs/final_choice.json, \$WORK_DIR/logs/compare192/final_choice.json,"
  say "       \$WEIGHTS_DIR/kaggle/package1/vesuvius-sheet-assets.zip); test_model.sh then needs --choice FILE"
elif run "$PY" -B scripts/testkit.py plan --choice "$choice" --dry-run --sums "$WEIGHTS_DIR/SHA256SUMS"; then
  say "[ OK ] inference choice resolves: $choice"
else
  say "[FAIL] inference choice $choice does not resolve (message above)"
fi

nf=$(grep -c '^\[FAIL\]' "$log"); nw=$(grep -c '^\[WARN\]' "$log"); no=$(grep -c '^\[ OK \]' "$log")
echo
echo "check_env: $no ok, $nw warnings, $nf failures"
[ "$nf" -eq 0 ]
