#!/usr/bin/env bash
# run_vm_ft192all_t256.sh (5 Dec 2026, VM): package 1's 192^3 member (ft192all, fold 2, wise50.pth) at 256^3 inference
# tiles on the 9 scroll-44430 validation volumes, for the registered tile amendment's confirmation step (only scored if
# arm B or C passes the bar). Mirrored, tile step 0.5, as the other tile arms.
set -u
R=/root/vesuvius-work; S=$R/scratch-1205; PR=$R/prob
source $R/final-test-1205/tools/env.sh
M192ALL=$R/results-ft192all/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres_192
{ head -n 1 $S/man_minfix.csv; grep ',44430,val,' $S/man_minfix.csv; } > $S/man_minfix_44430.csv
echo "$(date +%T) START ft192all t256 on $(($(wc -l < $S/man_minfix_44430.csv) - 1)) volumes"
python -B $S/sheet_predict_tile.py --model $M192ALL --fold 2 --checkpoint wise50.pth --manifest $S/man_minfix_44430.csv \
  --split val --out $PR/ft192all_wise50_tta_t256 --mirror --step 0.5 --tile 256 > $S/tiles_ft192all_wise50_tta_t256.log 2>&1
echo "$(date +%T) PRED ft192all_wise50_tta_t256 exit $? n=$(ls $PR/ft192all_wise50_tta_t256/*.npy 2>/dev/null | wc -l)"
