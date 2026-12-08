#!/usr/bin/env bash
# render_galleries.sh LABEL... - tagged review galleries (tools/render_review.py --masks) of the deployed validation masks
# of packages 1 (p1all-1205, VM test kit 5 Dec), 2 (p1-1205), 4 (p4-1206) and 3 (p3-1205) (VM test kit 6 Dec), with
# the test kit's per-volume official scores, hole-filled and raw labels. The header tag states the in-sample status:
# package 1 in two passes (the 13 volumes of scroll 53997 are in-sample for its 192³ member, the 9 of scroll 44430
# are not); package 4 is also drawn against package 2 on identical slices (<id>_vs_package_2.png).
set -u
W=$HOME/vesuvius-work; R=$W/final-repo; O=$W/vm-results/outputs1206; G=$W/vm-results/galleries1206
PY=$W/venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$G"
ids_of() {   # ids_of SCROLL MANIFEST
  awk -F, -v s="$1" 'NR > 1 && $2 == s {print $1}' "$2"
}
render() {   # render LABEL LV OUT TAG NAME MASKS SCORES [extra args...]
  local lab=$1 lv=$2 out=$3 tag=$4 name=$5 masks=$6 scores=$7; shift 7
  local man=$W/data/val_all/manifest.csv
  [ "$lv" = hole-filled ] && man=$W/data/val_closed/manifest.csv
  (cd "$R" && PYTHONPATH="$R" nice -n 5 "$PY" -B tools/render_review.py --manifest "$man" --masks "$masks" \
     --out "$out" --tag "$tag" --name "$name" --scores "$scores" --scores-labels "$lv" --labels "$lv" "$@") \
     >> "$G/render_${lab}_$lv.log" 2>&1
  echo "$(date +%T) $lab $lv exit $? $(tail -n 1 "$G/render_${lab}_$lv.log" | cut -c1-160)"
}
for lab in "$@"; do
  for lv in hole-filled raw; do
    out=$G/$lab/$lv
    if [ -e "$out" ]; then echo "$(date +%T) SKIP $lab $lv: $out exists"; continue; fi
    case $lab in
      p1all-1205)
        K=$W/vm-results/testkit-1205b/out
        render $lab $lv "$out" "Package 1 (p1all-1205, submitted 5 Dec) · IN-SAMPLE on this volume: its 192³ member was trained on scroll 53997" \
          "package 1" "$K/masks" "$K/panel_scores_$lv.csv" --ids $(ids_of 53997 $W/data/val_all/manifest.csv)
        render $lab $lv "$out" "Package 1 (p1all-1205, submitted 5 Dec) · out of sample on this volume (scroll 44430)" \
          "package 1" "$K/masks" "$K/panel_scores_$lv.csv" --ids $(ids_of 44430 $W/data/val_all/manifest.csv);;
      p1-1205)
        render $lab $lv "$out" "Package 2 (p1-1205, submitted 5 Dec) · out of sample: none of the 22 volumes in training" \
          "package 2" "$O/$lab/masks" "$O/$lab/panel_scores_$lv.csv";;
      p4-1206)
        render $lab $lv "$out" "Package 4 (p4-1206) · out of sample: none of the 22 volumes in training" \
          "package 4" "$O/$lab/masks" "$O/$lab/panel_scores_$lv.csv" \
          --compare-masks "$O/p1-1205/masks" --compare-name "package 2" --compare-scores "$O/p1-1205/panel_scores_$lv.csv" \
          --compare-scores-labels "$lv";;
      p3-1205)
        render $lab $lv "$out" "Package 3 (p3-1205, built, not submitted) · IN-SAMPLE: trained on all 22 validation volumes (training check only)" \
          "package 3" "$O/$lab/masks" "$O/$lab/panel_scores_$lv.csv";;
      *) echo "unknown label $lab";;
    esac
  done
done
