#!/usr/bin/env bash
# In-sample alignment check: predict 4 training-scroll volumes with own EMA ep2800 and M7 (laptop GPU, no mirroring),
# then the shift test. One GPU process at a time; pp_v6 (4 CPU workers) runs alongside (5 processes in total).
source $HOME/vesuvius-work/env.sh; cd <project-drive>; export PYTHONPATH=<project-drive>
W=$HOME/vesuvius-work; D=$W/scratch/insample; PY=$W/venv/bin/python; O=$D/out.txt
OWN=$W/vm-results/models/results-final/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres
echo "$(date +%T) start" > $O
$PY -m nnunet_comparison.sheet_predict --model $OWN --fold 1 --checkpoint ema_ep2800.pth --manifest $D/manifest.csv --split val --out $D/own >> $D/predict.log 2>&1 || echo "FAIL own predict" >> $O
$PY -m nnunet_comparison.sheet_predict --model <project-drive>/work/nnunet-m7 --fold 0 --checkpoint checkpoint_best.pth --manifest $D/manifest.csv --split val --out $D/m7 >> $D/predict.log 2>&1 || echo "FAIL m7 predict" >> $O
echo "$(date +%T) predicted" >> $O
$PY $D/shift_insample.py $D/manifest.csv $D/own $D/m7 >> $O 2>&1
echo "$(date +%T) done" >> $O
