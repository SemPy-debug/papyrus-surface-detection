#!/usr/bin/env bash
# package_kaggle.sh LABEL CONFIG MODEL_SPEC [MODEL_SPEC ...]
#   Build the private Kaggle input and notebook for the given models and frozen post-processing, bind them to
#   the Kaggle account, and replay the exact notebook cell offline on two local validation volumes.
#   MODEL_SPEC = RESULTS_FOLDER:FOLD:CHECKPOINT:WEIGHT (see tools/stage_private_sheet.py).
#   Upload and run are separate, deliberate steps printed at the end (they publish to Kaggle).
# Example:
#   tools/final/package_kaggle.sh own128 ~/vesuvius-work/post/final128_tta_v3/best.json \
#     ~/vesuvius-work/results-final/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres:1:checkpoint_final.pth:1.0
set -euo pipefail
source $HOME/vesuvius-work/env.sh
label=$1; cfg=$2; shift 2
out=$W/kaggle/stage-$label
models=(); for m in "$@"; do models+=(--model "$m"); done
cd $F
python tools/stage_private_sheet.py build --out $out "${models[@]}" --postprocess $cfg --mirror --label $label
python tools/stage_private_sheet.py bind --out $out --owner seraphimamvrazis
# offline replay on a competition-shaped folder with two validation CTs (one 320^3, one 256^3)
rep=$W/kaggle/replay-$label; rm -rf $rep; mkdir -p $rep/in/comp/test_images $rep/in/papyrus-surface-inputs $rep/out
ln -s $out/dataset/vesuvius-sheet-assets.zip $rep/in/papyrus-surface-inputs/
printf "id\n3978531923\n2544642863\n" > $rep/in/comp/test.csv
cp $W/data/val_raw/3978531923_img.tif $rep/in/comp/test_images/3978531923.tif
cp $W/data/val2_raw/2544642863_img.tif $rep/in/comp/test_images/2544642863.tif
python tools/stage_private_sheet.py replay --out $out --input $rep/in --output $rep/out --no-install
python - <<EOF
import json; d = json.load(open("$rep/out/inference.json")); print("replay:", json.dumps(d)[:400])
EOF
echo "Next (publishes to Kaggle, private):"
echo "  $W/kg datasets version -p $out/dataset -m '$label'   # or 'datasets create' for a new slug"
echo "  $W/kg kernels push -p $out/kernel"
