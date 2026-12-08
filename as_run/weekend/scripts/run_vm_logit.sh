#!/usr/bin/env bash
# run_vm_logit.sh (5 Dec 2026, report-only, on the VM): log-odds fusion of package 2's members, shipped post-processing.
set -u
R=/root/vesuvius-work; S=$R/scratch-1205; MPY=$R/metric/venv/bin/python; O=$R/post/rg-1205
export PYTHONPATH=$R/code PYTHONDONTWRITEBYTECODE=1
cd $R/code
echo "$(date +%T) fuse"
$MPY -B $S/fuse_probs_dev.py --mode logit --out $R/prob/ens_tta_logit $R/prob/avg5_128_tta:0.5 $R/prob/wise50_tta:0.5 | tail -n 1
for L in closed raw; do
  echo "$(date +%T) START logit $L"
  $MPY -B $S/try_extra2.py --prob $R/prob/ens_tta_logit --manifest $S/man_$L.csv --config $R/kaggle/post-p1-1205.json \
    --extra '{"op": "identity"}' --out $O/x_logit_ens_tta_$L --workers 5 2>&1 | grep -vE "Warning|warn" | tail -n 1 | cut -c1-330
done
echo "$(date +%T) VM LOGIT ALL DONE"
