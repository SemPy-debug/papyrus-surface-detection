#!/usr/bin/env bash
# build_from_choice.sh CHOICE_JSON [LABEL] — package a frozen inference choice as the private Kaggle input and offline
# notebook, and prove it end to end; nothing is uploaded to Kaggle here.
#  1. read the choice. train/transition_ft.sh writes $WORK_DIR/logs/compare192/final_choice.json (models with weights,
#     tile step, mirroring, post-processing tuned on the original labels; optional "fusion": "logit" averages log-odds);
#     tools/final/make_choice.py merges it with a separately tuned post-processing (e.g. grid v6 against the
#     hole-filled labels) and records "provenance". The build requires such a merged choice: a non-empty
#     "provenance" ("provenance": null does not count) and its "postprocess" (a merged choice without one fails).
#     ALLOW_UNMERGED=1 packages an unmerged choice on purpose; only such a choice may lack post-processing, and it
#     then falls back to configs/postprocess/m7_med15_lut_d2k.json and says so. The post-processing must load
#     strictly as a PostConfig, so a mistyped key fails here and not after the replay. "replay_ids" (two validation
#     CTs: listed in $VAL_MANIFEST and with a val_* role in configs/splits/split.csv; default 3978531923
#     2544642863) picks the replayed CTs. Each model "dir" is an nnU-Net results folder holding plans.json,
#     dataset.json and fold_N/<checkpoint>; a checkpoint given as an absolute path (e.g. a snapshot) is linked into
#     a staging copy of that folder. Every model is checked before anything is staged: the choice must name at
#     least one, and its folders and checkpoints must exist on this machine (transition_ft.sh writes the paths of
#     the machine that trained);
#  2. stage, bind and replay the package (tools/final/package_kaggle.sh: the replay CTs, network denied, no wheel
#     install);
#  3. score the returned masks with the official v15 metric (scrollsurf.evaluate); then tools/replay_match.py rebuilds
#     the masks from the stored validation probabilities of the choice's candidate ($WORK_DIR/prob/<candidate> or
#     $WORK_DIR/prob/vm_<candidate>) with the shipped post-processing, and the build fails unless they agree
#     (Dice >= 0.999). Without those probabilities the build fails before staging (ALLOW_NO_MATCH=1 accepts a package
#     without the mask check, on purpose);
#  4. print the shipped post-processing (grid label, cache key = first 16 hex digits of the SHA-1 of
#     PostConfig.to_json(), every field) and save it as $WORK_DIR/kaggle/replay-<LABEL>/shipped_postprocess.txt,
#     next to a copy of the choice (choice.json), the scores and the mask check.
# Env for a package with a credited public checkpoint: CREDIT, NOTICE, SUFFIX (see package_kaggle.sh).
set -euo pipefail
source "$(dirname "$0")/../env.sh"
choice=$(readlink -f "${1:?usage: build_from_choice.sh CHOICE_JSON [LABEL]}"); label=${2:-final-$(date +%m%d-%H%M)}
DEF=$P/configs/postprocess/m7_med15_lut_d2k.json
post=$W/kaggle/post-$label.json; mkdir -p "$W/kaggle"
[ -e "$W/kaggle/stage-$label" ] && { echo "stage folder exists: $W/kaggle/stage-$label (choose another label)"; exit 1; }
spec=$(python3 - "$choice" "$DEF" "$post" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
for k in ("models", "mirror", "step"):
    if k not in c:
        sys.exit(f"FAIL: the choice lacks {k!r}")
if not isinstance(c["models"], list) or not c["models"]:
    sys.exit("FAIL: the choice has no models")
for m in c["models"]:
    miss = [k for k in ("dir", "fold", "checkpoint", "weight") if k not in m]
    if miss:
        sys.exit(f"FAIL: a model entry lacks {', '.join(miss)}: {m}")
merged = bool(c.get("provenance"))   # "provenance": null (or empty) is not a merged choice
post, grid = c.get("postprocess"), c.get("postprocess_grid") or "unknown"
if merged and not post:
    sys.exit("FAIL: a merged choice must carry its post-processing (postprocess is null or missing); "
             "merge it again with tools/final/make_choice.py")
rids = c.get("replay_ids", ["3978531923", "2544642863"])
rids = [str(i) for i in rids] if isinstance(rids, list) else [repr(rids)]
if len(rids) != 2 or len(set(rids)) != 2 or not all(i.isdigit() for i in rids):
    sys.exit(f"FAIL: replay_ids must name two different CT ids, not {rids}")
if not post:
    print("WARN: the choice has no tuned post-processing; using the frozen default", sys.argv[2], file=sys.stderr)
    post, grid = json.load(open(sys.argv[2])), "frozen default (configs/postprocess/m7_med15_lut_d2k.json)"
json.dump(post, open(sys.argv[3], "w"), indent=2)
print("MIRROR", 1 if c["mirror"] else 0)
print("FUSION", c.get("fusion", "prob"))
print("STEP", c["step"])
print("CANDIDATE", c.get("validation_candidate", "?"))
print("REPLAY", *rids)
print("GRID", grid)
print("MERGED", 1 if merged else 0)
for m in c["models"]:
    print("MODEL", m["dir"], m["fold"], m["checkpoint"], m["weight"], m.get("configuration", "?"))
PY
)
echo "$spec"
if [ "$(echo "$spec" | awk '$1=="MERGED"{print $2}')" != 1 ]; then
  [ "${ALLOW_UNMERGED:-}" = 1 ] || { echo "FAIL: $choice has no provenance (missing, null or empty): merge it with tools/final/make_choice.py (or set ALLOW_UNMERGED=1 on purpose)"; exit 1; }
  echo "WARN: packaging a choice without provenance (ALLOW_UNMERGED=1)"
fi
"$MPY" -c "
import json, sys
from nnunet_comparison.sheet_postprocess import PostConfig
PostConfig(**json.load(open(sys.argv[1])))" "$post" || { echo "FAIL: $post does not load strictly as a PostConfig"; exit 1; }
rids=$(echo "$spec" | awk '$1=="REPLAY"{print $2, $3}'); grid=$(echo "$spec" | sed -n 's/^GRID //p')
split=$P/configs/splits/split.csv
rows=$(for i in $rids; do
  grep "^$i," "$VAL_MANIFEST" || { echo "FAIL: replay CT $i is not in $VAL_MANIFEST" >&2; exit 1; }
  awk -F, -v id="$i" 'NR > 1 && ($1 "") == (id "") && $4 ~ /^val_/ {f = 1} END {exit !f}' "$split" \
    || { echo "FAIL: replay CT $i is not a validation CT of configs/splits/split.csv" >&2; exit 1; }
done)
cand=$(echo "$spec" | sed -n 's/^CANDIDATE //p'); pdir=
for p in "$W/prob/$cand" "$W/prob/vm_$cand"; do [ -d "$p" ] && { pdir=$p; break; }; done
if [ -n "$pdir" ]; then   # the mask check needs both replay CTs
  for i in $rids; do [ -s "$pdir/$i.npy" ] || { echo "FAIL: $pdir has no $i.npy for the mask check of replay CT $i"; exit 1; }; done
else
  echo "no stored validation probabilities of $cand ($W/prob/$cand or $W/prob/vm_$cand)"
  [ "${ALLOW_NO_MATCH:-}" = 1 ] || { echo "FAIL: the mask check cannot run (set ALLOW_NO_MATCH=1 to accept a package without it)"; exit 1; }
fi
n=0
while read -r kind dir fold ck w cfg; do   # every model is checked before anything is staged
  [ "$kind" = MODEL ] || continue
  n=$((n + 1))
  case $ck in /*) wts=$ck;; *) wts=$dir/fold_$fold/$ck;; esac
  for f in "$dir/plans.json" "$dir/dataset.json" "$wts"; do
    [ -s "$f" ] || { echo "FAIL: model $n ($cfg): $f is missing or empty (the results folder and checkpoint named by the choice must exist on this machine)"; exit 1; }
  done
done <<< "$spec"
[ "$n" -ge 1 ] || { echo "FAIL: the choice has no models"; exit 1; }
models=()
while read -r kind dir fold ck w cfg; do
  [ "$kind" = MODEL ] || continue
  case $ck in
    /*)  # a checkpoint outside the results folder: link it into a staging copy of the folder
      sdir=$W/kaggle/models-$label/$(basename "$dir"); mkdir -p "$sdir/fold_$fold"
      cp "$dir/plans.json" "$dir/dataset.json" "$sdir/"; ln -sfn "$ck" "$sdir/fold_$fold/$(basename "$ck")"
      dir=$sdir; ck=$(basename "$ck");;
  esac
  { [ -s "$dir/fold_$fold/$ck" ] && [ -s "$dir/plans.json" ] && [ -s "$dir/dataset.json" ]; } \
    || { echo "FAIL: model folder $dir lacks plans.json, dataset.json or fold_$fold/$ck"; exit 1; }
  models+=("$dir:$fold:$ck:$w"); echo "model $(basename "$dir") ($cfg) $ck weight $w"
done <<< "$spec"
[ ${#models[@]} -ge 1 ] || { echo "FAIL: the choice has no models"; exit 1; }
[ ${#models[@]} -eq "$(echo "$spec" | grep -c "^MODEL ")" ] || { echo "FAIL: not every model was staged"; exit 1; }
MIRROR=$(echo "$spec" | awk '$1=="MIRROR"{print $2}') STEP=$(echo "$spec" | awk '$1=="STEP"{print $2}') \
FUSION=$(echo "$spec" | awk '$1=="FUSION"{print $2}') REPLAY_IDS="$rids" \
  "$P/tools/final/package_kaggle.sh" "$label" "$post" "${models[@]}"
rep=$W/kaggle/replay-$label
cp "$choice" "$rep/choice.json"
cd "$rep/out" && rm -rf masks && mkdir masks && python3 -m zipfile -e submission.zip masks
{ printf "id,scroll_id,split,image,label\n"; echo "$rows"; } > "$rep/manifest.csv"
cd "$P" && nice -n 5 "$MPY" -m scrollsurf.evaluate --manifest "$rep/manifest.csv" --predictions "$rep/out/masks" \
  --output "$rep/scores.json" --split val
if [ -n "$pdir" ]; then   # label-independent check: replayed masks vs post-processing of the stored validation probabilities
  nice -n 5 "$MPY" "$P/tools/replay_match.py" --masks "$rep/out/masks" --prob "$pdir" --postprocess "$post" \
    | tee "$rep/match.txt" || true
  grep -q "^REPLAY MATCH" "$rep/match.txt" \
    || { echo "FAIL: the replay does not reproduce the validation masks of $cand ($rep/match.txt)"; exit 1; }
else
  echo "WARN: mask check not run (ALLOW_NO_MATCH=1)"
fi
"$MPY" - "$post" "$grid" <<'PY' | tee "$rep/shipped_postprocess.txt"
import hashlib, json, sys
from nnunet_comparison.sheet_postprocess import PostConfig
d = json.load(open(sys.argv[1])); cfg = PostConfig(**d)
print(f"SHIPPED post-processing: grid {sys.argv[2]}; key {hashlib.sha1(cfg.to_json().encode()).hexdigest()[:16]}; "
      + ", ".join(f"{k}={d[k]}" for k in sorted(d)))
PY
echo "replay $label done (CTs $rids): scores in $rep/scores.json"
