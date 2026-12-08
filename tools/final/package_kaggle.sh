#!/usr/bin/env bash
# package_kaggle.sh LABEL CONFIG MODEL_SPEC [MODEL_SPEC ...]
#   Build the private Kaggle input and notebook for the given models and frozen post-processing, bind them to
#   the Kaggle account (KAGGLE_OWNER in .env), and replay the exact notebook cell offline on two validation volumes.
#   MODEL_SPEC = RESULTS_FOLDER:FOLD:CHECKPOINT:WEIGHT (see tools/stage_private_sheet.py).
#   Env: MIRROR (1 = mirroring test-time augmentation, 0 = off), STEP (tile step, 0.5), FUSION (prob or logit);
#   REPLAY_IDS: the replayed validation CTs, images from $DATA_DIR/train_images (default "3978531923 2544642863":
#   one 320^3 and one 256^3 volume; tools/final/build_from_choice.sh passes the choice's "replay_ids"). Every id
#   must be a validation CT: listed in $VAL_MANIFEST and with a val_* role in configs/splits/split.csv; a sealed
#   CT (role sealed_*) is refused before any of its files is looked at, also when this script runs on its own;
#   for a package that fuses a credited public checkpoint: CREDIT (sentence for the notebook), NOTICE (its model
#   card, shipped under licenses/), SUFFIX (its own dataset and notebook slugs).
#   Upload and run are separate, deliberate steps printed at the end (they publish to Kaggle).
# Example:
#   tools/final/package_kaggle.sh own128 $WORK_DIR/post/final128_tta_v3/best.json \
#     $WORK_DIR/results-final/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres:1:checkpoint_final.pth:1.0
set -euo pipefail
source "$(dirname "$0")/../env.sh"
[ -n "$KAGGLE_OWNER" ] || { echo "package_kaggle.sh: set KAGGLE_OWNER in .env" >&2; exit 1; }
label=$1; cfg=$(readlink -f "$2"); shift 2
out=$W/kaggle/stage-$label
ids=${REPLAY_IDS:-3978531923 2544642863}
split=$P/configs/splits/split.csv
[ "$(echo $ids | wc -w)" -ge 1 ] || { echo "package_kaggle.sh: REPLAY_IDS names no CT" >&2; exit 1; }
[ -s "$split" ] || { echo "package_kaggle.sh: no split table $split" >&2; exit 1; }
[ -s "$VAL_MANIFEST" ] || { echo "package_kaggle.sh: no validation manifest $VAL_MANIFEST (VAL_MANIFEST): the replay CTs cannot be checked" >&2; exit 1; }
seen=" "
for i in $ids; do   # every id is checked before any image is looked at and before the build, which takes minutes
  case $i in *[!0-9]*) echo "package_kaggle.sh: replay id '$i' is not a CT id" >&2; exit 1;; esac
  case $seen in *" $i "*) echo "package_kaggle.sh: replay CT $i is named twice" >&2; exit 1;; esac
  seen="$seen$i "
  role=$(awk -F, -v id="$i" 'NR > 1 && ($1 "") == (id "") {sub(/\r$/, "", $4); print $4; exit}' "$split")
  case $role in sealed*) echo "package_kaggle.sh: replay CT $i is a sealed CT ($role in configs/splits/split.csv): never replayed" >&2; exit 1;; esac
  awk -F, -v id="$i" 'NR > 1 && ($1 "") == (id "") {f = 1} END {exit !f}' "$VAL_MANIFEST" \
    || { echo "package_kaggle.sh: replay CT $i is not in the validation manifest $VAL_MANIFEST" >&2; exit 1; }
  case $role in val_*) ;; *) echo "package_kaggle.sh: replay CT $i is not a validation CT of configs/splits/split.csv (role: ${role:-not listed})" >&2; exit 1;; esac
done
for i in $ids; do
  [ -f "$DATA_DIR/train_images/$i.tif" ] || { echo "package_kaggle.sh: no image $DATA_DIR/train_images/$i.tif (replay CT $i)" >&2; exit 1; }
done
models=(); for m in "$@"; do models+=(--model "$m"); done
mflag=; [ "${MIRROR:-1}" = 1 ] && mflag=--mirror
extra=(); [ -n "${CREDIT:-}" ] && extra+=(--credit "$CREDIT"); [ -n "${NOTICE:-}" ] && extra+=(--notice "$NOTICE")
cd "$P"
python tools/stage_private_sheet.py build --out "$out" "${models[@]}" --postprocess "$cfg" $mflag --step "${STEP:-0.5}" \
  --fusion "${FUSION:-prob}" --label "$label" "${extra[@]}"
python tools/stage_private_sheet.py bind --out "$out" --owner "$KAGGLE_OWNER" ${SUFFIX:+--suffix "$SUFFIX"}
# offline replay on a competition-shaped folder with the replay CTs
rep=$W/kaggle/replay-$label; rm -rf "$rep"; mkdir -p "$rep/in/comp/test_images" "$rep/in/papyrus-surface-inputs" "$rep/out"
ln -s "$out/dataset/vesuvius-sheet-assets.zip" "$rep/in/papyrus-surface-inputs/"
{ echo id; for i in $ids; do echo "$i"; done; } > "$rep/in/comp/test.csv"
for i in $ids; do cp "$DATA_DIR/train_images/$i.tif" "$rep/in/comp/test_images/$i.tif"; done
python tools/stage_private_sheet.py replay --out "$out" --input "$rep/in" --output "$rep/out" --no-install
python - "$rep/out/inference.json" <<'PY'
import json, sys; d = json.load(open(sys.argv[1])); print("replay:", json.dumps(d)[:400])
PY
echo "staged: $out; replay ($(echo $ids)): $rep/out"
echo "Next (publishes to Kaggle, private): tools/final/publish_kaggle.sh $out '$label'"
