#!/usr/bin/env bash
# pred22.sh SNAP NAME [sheet_predict args] — predict all 22 validation volumes (13 of scroll 53997, 9 of 44430) from
# snapshots/SNAP into prob/NAME, for post-processing tuning on the full validation set; logs "EVALP22 NAME ...".
source $HOME/vesuvius-work/env.sh; cd $P
snap=$1; name=$2; shift 2
D=$W/results-final/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres; M=$W/data/val_all/manifest.csv
cp $W/snapshots/$snap $D/fold_1/p22_$name.pth; out=$W/prob/$name; rm -rf $out; t0=$(date +%s)
python -m nnunet_comparison.sheet_predict --model $D --fold 1 --checkpoint p22_$name.pth --manifest $M --split val \
  --out $out "$@" > $W/logs/p22_$name.log 2>&1
rc=$?; rm -f $D/fold_1/p22_$name.pth
echo "$(date -Is) EVALP22 $name ($snap $*): rc $rc, $(( $(date +%s) - t0 )) s, $(ls $out/*.npz 2>/dev/null | wc -l) volumes" >> $W/logs/arms.txt
