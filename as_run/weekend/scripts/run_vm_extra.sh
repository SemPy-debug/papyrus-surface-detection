#!/usr/bin/env bash
# run_vm_extra.sh (5 Dec 2026, report-only, on the VM): the cheap research candidates on package 2's probabilities,
# hole-filled labels first, then raw labels: shell blanking + dust, per-octant slivers, Gaussian mask smoothing.
set -u
R=/root/vesuvius-work; S=$R/scratch-1205; MPY=$R/metric/venv/bin/python; O=$R/post/rg-1205
export PYTHONPATH=$R/code PYTHONDONTWRITEBYTECODE=1
cd $R/code
for L in closed raw; do
  for X in '{"op": "shell"}' '{"op": "octant"}' '{"op": "gauss"}'; do
    n=$(echo "$X" | sed -E 's/.*"op": "([a-z]+)".*/\1/')
    echo "$(date +%T) START $n $L"
    $MPY -B $S/try_extra2.py --prob $R/prob/ens_tta --manifest $S/man_$L.csv --config $R/kaggle/post-p1-1205.json \
      --extra "$X" --out $O/x_${n}_ens_tta_$L --workers 7 2>&1 | grep -vE "Warning|warn" | tail -n 1 | cut -c1-330
  done
done
echo "$(date +%T) VM EXTRA ALL DONE"
