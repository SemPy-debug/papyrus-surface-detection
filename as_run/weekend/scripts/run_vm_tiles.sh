#!/usr/bin/env bash
# run_vm_tiles.sh (5 Dec 2026, on the VM): the registered larger-tile arms (decision_bar amendment after 13:15).
# Predictions on the A100 (three in parallel), fusion 0.5/0.5 (fuse_probs), then scoring with A's shipped config:
# val_minfix first (primary), then val_closed. Arms: A = 128@192 + 192@192 (shipped wise50_tta); B = 128@256 + 192@256;
# C = 128@128 (shipped avg5_128_tta) + 192@256.
set -u
R=/root/vesuvius-work; S=$R/scratch-1205; O=$R/post/rg-1205; PR=$R/prob
source $R/final-test-1205/tools/env.sh
MPY=$R/metric/venv/bin/python
M128=$R/results-final/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres
M192=$R/results-ft192/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres_192
echo "$(date +%T) START tiles (python $(command -v python))"
pred() { python -B $S/sheet_predict_tile.py --model $1 --fold 1 --checkpoint $2 --manifest $S/man_minfix.csv --split val \
           --out $PR/$3 --mirror --step 0.5 --tile $4 > $S/tiles_$3.log 2>&1; echo "$(date +%T) PRED $3 exit $? n=$(ls $PR/$3/*.npy 2>/dev/null | wc -l)"; }
pred $M128 avg5_128.pth avg5_128_tta_t192 192 &
pred $M128 avg5_128.pth avg5_128_tta_t256 256 &
pred $M192 wise50.pth wise50_tta_t256 256 &
wait
cd $R/final-test-1205
fuse() { python -B -m nnunet_comparison.fuse_probs --out $PR/$1 $PR/$2:0.5 $PR/$3:0.5 2>&1 | tail -n 1; }
fuse ens_tile_A avg5_128_tta_t192 wise50_tta
fuse ens_tile_B avg5_128_tta_t256 wise50_tta_t256
fuse ens_tile_C avg5_128_tta wise50_tta_t256
cd $R/code
export PYTHONPATH=$R/code
for L in minfix closed; do
  for a in A B C; do
    $MPY -B $S/try_extra3.py --prob $PR/ens_tile_$a --manifest $S/man_$L.csv --config $R/kaggle/post-p1-1205.json \
      --extra '{"op": "identity"}' --out $O/tile_${a}_$L --workers 7 2>&1 | grep -vE "Warning|warn" | tail -n 1 | cut -c1-300 \
      | sed "s/^/$L tile_$a /"
  done
done
echo "$(date +%T) VM TILES ALL DONE"
