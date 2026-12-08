#!/usr/bin/env bash
# stage_m7only.sh [LABEL] [--no-copy]   (default LABEL m7only-1204b; --no-copy: build/check on the laptop only) — the
# M7-only package for the report-only 106-volume scoring:
#   the public surface_m7_nnunet checkpoint (laptop: <project-drive>/work/nnunet-m7, fold_0/checkpoint_best.pth; not
#   on the VM), weight 1.0, no mirroring, tile step 0.5 (the settings of the M7 validation probabilities prob/m7),
#   post-processing post/cfgs/m7_med15_lut_d2k.json, its model card shipped under licenses/.
# 1. build on the laptop (skipped if ~/vesuvius-work/kaggle/stage-LABEL exists) with scratch/ext106/build_m7only.py:
#    tools/stage_private_sheet.py build with its credit option, and a notebook introduction that credits the checkpoint
#    to the 1st-place team and does not describe it as our own or a fused model. Never bound to a Kaggle account: this
#    package is never uploaded or submitted. An existing stage is checked the same way: stage-m7only-1204 (built
#    earlier with the stock introduction of a fused package) is refused; m7only-1204b replaces it;
# 2. copy it to the VM as /root/vesuvius-work/kaggle-test/stage-LABEL (ext106.sh LABEL --copy-stage: SHA-256 checked,
#    refused if that label holds another package);
# 3. print the driver commands. Optional 2-CT check first (VM GPU, ~2 min): ext106.sh LABEL --test, whose raw-label
#    scores should be close to the M7 validation cache post/m7_m7_med15_lut_d2k/cache (same probabilities up to GPU
#    rounding: 0.617063 for 2770853879, 0.700588 for 2544642863); then, after the freeze, the report: ext106.sh LABEL.
CREDIT=${CREDIT:-"surface_m7_nnunet (public checkpoint, Apache-2.0) is the nnU-Net component (internally m7) of the 1st-place solution of the Kaggle Vesuvius Challenge - Surface Detection: it was trained by the 1st-place team, and all credit for it goes to them (model card under licenses/)."}
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1   # no bytecode, in particular not in <project-drive>/tools (build_m7only.py loads a tool from there)
K=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
label=m7only-1204b; nocopy=0
for a in "$@"; do
  case $a in
    --no-copy) nocopy=1;;
    -h|--help) sed -n '2,/^CREDIT=/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0;;
    -*) echo "unknown option $a"; exit 2;;
    *) label=$a;;
  esac
done
[[ $label =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad label $label"; exit 2; }
W=$HOME/vesuvius-work; F=<project-drive>
M7=$F/work/nnunet-m7; PP=$W/post/cfgs/m7_med15_lut_d2k.json; out=$W/kaggle/stage-$label
mountpoint -q <drive-mount> && [ -f "$F/<marker-file>" ] || { echo "F: is not available (<drive-mount> not mounted or $F/<marker-file> missing); nothing built or copied"; exit 1; }
if [ -e "$out" ]; then
  [ -s "$out/handoff.json" ] && [ -s "$out/dataset/vesuvius-sheet-assets.zip" ] || { echo "incomplete stage folder: $out"; exit 1; }
  python3 -B "$K/build_m7only.py" --repo "$F" --check-stage "$out" \
    || { echo "REFUSED: $out is not a correctly described M7-only package; build it under a new label"; exit 1; }
  echo "using the existing laptop stage $out"
else
  { [ -s "$M7/fold_0/checkpoint_best.pth" ] && [ -s "$M7/plans.json" ] && [ -s "$M7/dataset.json" ] && [ -s "$M7/README.md" ]; } \
    || { echo "M7 folder $M7 incomplete"; exit 1; }
  source "$W/env.sh"
  python -B "$K/build_m7only.py" --repo "$F" --out "$out" --model "$M7:0:checkpoint_best.pth:1.0" --postprocess "$PP" \
    --step 0.5 --label "$label" --credit "$CREDIT" --notice "$M7/README.md"
fi
sha=$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["archive_sha256"])' "$out/handoff.json")
[ "$(sha256sum "$out/dataset/vesuvius-sheet-assets.zip" | cut -d' ' -f1)" = "$sha" ] || { echo "laptop archive != handoff.json"; exit 1; }
echo "laptop stage $out: archive sha256 $sha ($(stat -c %s "$out/dataset/vesuvius-sheet-assets.zip") bytes)"
if [ $nocopy = 1 ]; then echo "--no-copy: not copied to the VM; run again without --no-copy to copy it"; exit 0; fi
"$K/ext106.sh" "$label" --copy-stage
echo "ready. 2-CT check: ~/vesuvius-work/scratch/ext106/ext106.sh $label --test"
echo "report (after the freeze): setsid nohup ~/vesuvius-work/scratch/ext106/ext106.sh $label > ~/vesuvius-work/logs/ext106_$label.out 2>&1 < /dev/null &"
