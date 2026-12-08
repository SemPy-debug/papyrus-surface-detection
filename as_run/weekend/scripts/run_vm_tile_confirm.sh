#!/usr/bin/env bash
# run_vm_tile_confirm.sh ARM (5 Dec 2026, VM): confirmation step of the registered tile amendment, run only for an arm
# that passed the bar: package 1's members (avg5_128.pth + ft192all wise50.pth, 0.5/0.5) with the arm's tile sizes on
# the 9 scroll-44430 validation volumes (unseen by both members), scored with A's = package 1's shipped config.
# A: 128@192 + ft192all@192 (prob/ft192all_wise50_tta22, as shipped); B: 128@256 + ft192all@256; C: 128@128 + ft192all@256.
set -u
ARM=$1
R=/root/vesuvius-work; S=$R/scratch-1205; O=$R/post/rg-1205; PR=$R/prob
source $R/final-test-1205/tools/env.sh
MPY=$R/metric/venv/bin/python
case $ARM in
  A) M1=avg5_128_tta_t192; M2=ft192all_wise50_tta22 ;;
  B) M1=avg5_128_tta_t256; M2=ft192all_wise50_tta_t256 ;;
  C) M1=avg5_128_tta;      M2=ft192all_wise50_tta_t256 ;;
  *) echo "arm A, B or C"; exit 2 ;;
esac
echo "$(date +%T) START confirm $ARM ($M1 + $M2)"
cd $R/final-test-1205
python -B -m nnunet_comparison.fuse_probs --out $PR/p1_tile_$ARM $PR/$M1:0.5 $PR/$M2:0.5 2>&1 | tail -n 1
cd $R/code; export PYTHONPATH=$R/code
$MPY -B $S/try_extra3.py --prob $PR/p1_tile_$ARM --manifest $S/man_minfix_44430.csv --config $R/kaggle/post-p1-1205.json \
  --extra '{"op": "identity"}' --out $O/p1_tile_${ARM}_minfix44430 --workers 7 2>&1 | grep -vE "Warning|warn" | tail -n 1 | cut -c1-300
echo "$(date +%T) CONFIRM $ARM DONE"
