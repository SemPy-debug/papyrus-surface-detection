#!/usr/bin/env bash
# In-sample check with package 1's weights (5 Dec, laptop GPU): the same 4 training-scroll volumes and the same shift
# test as the 4 Dec audit (scratch/insample, own EMA ep2800 vs M7, no mirroring). Members as deployed: 128^3 avg5_128
# (fold 1) and 192^3 ft192all wise50 (fold 2), mirrored, step 0.5, fused 0.5 / 0.5 (128^3 first); probability >= 0.5.
set -u
source <laptop-work>/env.sh
W=<laptop-work>; F=<project-drive>; D=$W/scratch/insample-final-1205; PY=$W/venv/bin/python; O=$D/out.txt
MAN=$W/scratch/insample/manifest.csv
M128=$W/vm-results/models/results-final/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres
M192=$W/vm-results/models/results-ft192all/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres_192
export PYTHONDONTWRITEBYTECODE=1
cd $F
echo "$(date +%T) start" > $O
flock $W/logs/score.lock env PYTHONPATH=$F nice -n 5 $PY -B -m nnunet_comparison.sheet_predict --model $M128 --fold 1 --checkpoint avg5_128.pth --manifest $MAN --split val --out $D/m128 --step 0.5 --mirror >> $D/predict.log 2>&1 || echo "FAIL m128 predict" >> $O
flock $W/logs/score.lock env PYTHONPATH=$F nice -n 5 $PY -B -m nnunet_comparison.sheet_predict --model $M192 --fold 2 --checkpoint wise50.pth --manifest $MAN --split val --out $D/m192all --step 0.5 --mirror >> $D/predict.log 2>&1 || echo "FAIL m192all predict" >> $O
PYTHONPATH=$F nice -n 5 $PY -B -m nnunet_comparison.fuse_probs --out $D/p1 $D/m128:0.5 $D/m192all:0.5 >> $D/predict.log 2>&1 || echo "FAIL fusion" >> $O
echo "$(date +%T) predicted" >> $O
nice -n 5 $PY -B $W/scratch/insample/shift_insample.py $MAN $D/p1 $D/m128 $D/m192all $W/scratch/insample/m7 >> $O 2>&1
echo "$(date +%T) done" >> $O
