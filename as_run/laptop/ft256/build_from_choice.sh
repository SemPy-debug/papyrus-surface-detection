#!/usr/bin/env bash
# build_from_choice.sh [CHOICE_JSON] [LABEL] — package the VM's frozen inference choice as the private Kaggle input and
# offline notebook, and prove it end to end; nothing is uploaded to Kaggle here.
#  1. read the choice (default: the VM's logs/compare192/final_choice.json from transition_ft.sh: models with weights,
#     tile step, mirroring, tuned post-processing); without a tuned post-processing it falls back to the frozen default
#     configuration and says so. A model's checkpoint may also be an absolute VM path (e.g. snapshots/ema_ep1000.pth);
#     a model "dir" under /mnt/ or /home/ is a laptop folder (a Colab model pulled to F:: plans.json, dataset.json,
#     fold_N/<checkpoint>) used in place; "fusion": "logit" in the choice averages log-odds instead of probabilities;
#  2. pull each checkpoint with a SHA-256 check (vm_get.sh, to F:) plus its run's plans.json and dataset.json;
#  3. stage the archive and notebook (tools/stage_private_sheet.py build + bind);
#  4. replay the exact notebook cell on the VM GPU against a competition-shaped folder with two validation CTs
#     (3978531923, 320^3; 2544642863, 256^3; network denied, no wheel install) and score the returned masks with the
#     official metric on the laptop CPU; then tools/replay_match.py rebuilds both masks from the laptop copy of the
#     validation probabilities (prob/<candidate> or prob/vm_<candidate>) and fails unless they agree (Dice >= 0.999).
# Env for a package with a credited public checkpoint (package 2): CREDIT (sentence for the notebook), NOTICE (its
# model card, shipped under licenses/), SUFFIX (e.g. m7: its own private dataset and notebook slugs).
# Changes of 4 Dec 19:00 (readiness review):
#  - the choice must come from scratch/make_p1_choice.py (it carries "provenance": the VM choice merged with the closed-label
#    post-processing); ALLOW_UNMERGED=1 builds a raw VM choice on purpose. The post-processing must load strictly
#    (PostConfig(**json)), so a mistyped key fails here and not after the replay.
#  - "replay_ids" in the choice (two CTs, default 3978531923 2544642863) picks the replayed CTs: a package trained on the
#    scroll-53997 CTs (ft192all) must replay scroll-44430 CTs, e.g. 2770853879 (320^3) and 2544642863 (256^3).
#  - a cached checkpoint is reused only if its SHA-256 equals the VM file; scp runs under timeout.
#  - REPLAY_ON=laptop replays on the laptop GPU (VM GPU unusable); the default is the VM.
#  - no laptop copy of the candidate's validation probabilities is a FAIL (ALLOW_NO_MATCH=1 accepts it on purpose).
#  - the shipped post-processing (grid, sha1 key, fields) is printed at the end and saved as shipped_postprocess.txt.
# Changes of 4 Dec 20:40 (review of the evening fixes, BUILD-V3 and BUILD-3):
#  - SUFFIX is required (decision_bar rule 6: fresh slugs for each final package); ALLOW_DEFAULT_SLUG=1 binds the old
#    default slugs on purpose (their notebook already has versions 1-2).
#  - the laptop copy of the candidate's validation probabilities is looked up, and the ALLOW_NO_MATCH gate applied, right
#    after the strict post-processing check, so a missing folder fails before any transfer (the check itself still runs
#    at the end).
# Changes of 4 Dec 22:40 (decision_bar 22:13 operational definitions; review BFC-1, BFC-2 and the repo-kit D4 finding):
#  - SUFFIX must be a registered suffix (p1f, p1all, p1c, p2f, m7, p3; re-push p1f2, p1all2, p1c2, p2f2, p32) and not already
#    bound by a staged package in ~/vesuvius-work/kaggle (bind writes <owner>/papyrus-surface-detection-<SUFFIX> into
#    stage-*/kernel/kernel-metadata.json and <owner>/papyrus-surface-inputs-<SUFFIX> into
#    stage-*/dataset/dataset-metadata.json); both are checked before any transfer. ALLOW_SUFFIX_REUSE=1 reuses a bound
#    suffix on purpose (a rebuild of a package that was never published).
#  - "provenance" counts as merged only as a non-empty object ("provenance": null or {} is unmerged: FAIL unless
#    ALLOW_UNMERGED=1). A merged choice whose postprocess is null, missing or empty FAILS (no fallback to the frozen
#    default); only an unmerged choice built with ALLOW_UNMERGED=1 still falls back, with its WARN.
#  - the early gate also fails when the choice names no validation_candidate (missing, null or empty: the empty name
#    used to resolve to prob/ itself) or when the folder lacks a replay CT's <id>.npy (the mask check at the end needs
#    both); ALLOW_NO_MATCH=1 still accepts a package without the mask check on purpose.
# Changes of 5 Dec 00:07 (review V4): the suffix-reuse scan decodes stage metadata with errors="replace", so a file with
#    non-UTF-8 bytes goes through the JSON or text search (listed if it names the suffix) instead of stopping every
#    build with a UnicodeDecodeError traceback.
set -euo pipefail
choice=${1:-}; label=${2:-final-$(date +%m%d-%H%M)}
V=root@<vm-host>; E="$HOME/vesuvius-work/vmssh"; L=$HOME/vesuvius-work/vm-results; R=/root/vesuvius-work
SN=<project-drive>/runs/vm-final/snapshots; DEF=$HOME/vesuvius-work/post/cfgs/m7_med15_lut_d2k.json
[ -n "${SUFFIX:-}" ] || [ "${ALLOW_DEFAULT_SLUG:-}" = 1 ] || {
  echo "FAIL: set SUFFIX (p1f, p1all, p1c, p2f or m7; a re-push: p1f2, p1all2, p1c2, p2f2): decision_bar rule 6 needs fresh" \
       "slugs (ALLOW_DEFAULT_SLUG=1 binds the old default slugs on purpose)"; exit 1; }
if [ -n "${SUFFIX:-}" ]; then   # registered (decision_bar 22:13) and not bound yet by a staged package: before any transfer
  case $SUFFIX in
    p1f|p1all|p1c|p2f|m7|p1f2|p1all2|p1c2|p2f2|p3|p32|p4|p42) ;;   # p4 / p42: package 4 (decision_bar 5 Dec 20:53)
    p4dry) echo "NOTE: SUFFIX p4dry is the package-4 dry run (CC2): never published; the submission policy refuses it";;
    *) echo "FAIL: SUFFIX $SUFFIX is not registered (decision_bar 22:13: p1f, p1all, p1c, p2f, m7; a re-push: p1f2, p1all2," \
            "p1c2, p2f2)"; exit 1;;
  esac
  used=$(python3 - "$SUFFIX" "$HOME"/vesuvius-work/kaggle/stage-*/kernel/kernel-metadata.json \
         "$HOME"/vesuvius-work/kaggle/stage-*/dataset/dataset-metadata.json <<'EOF'
import json, sys
want = (f"papyrus-surface-detection-{sys.argv[1]}", f"papyrus-surface-inputs-{sys.argv[1]}")   # tools/stage_private_sheet.py bind
for f in sys.argv[2:]:
    try:
        text = open(f, encoding="utf-8", errors="replace").read()   # review V4: bad bytes become U+FFFD, no traceback
    except OSError:   # no such file: an unmatched pattern, or a stage folder that was never bound
        continue
    try:
        slug = str(json.loads(text).get("id", ""))
        hit = slug.split("/", 1)[-1] in want
    except (ValueError, AttributeError):
        slug, hit = "unreadable metadata", any(f'/{w}"' in text for w in want)
    if hit:
        print(f"{f} ({slug})")
EOF
)
  if [ -n "$used" ]; then
    [ "${ALLOW_SUFFIX_REUSE:-}" = 1 ] || {
      echo "FAIL: SUFFIX $SUFFIX is already bound by a staged package (a published package keeps its slugs: use a fresh" \
           "registered suffix; ALLOW_SUFFIX_REUSE=1 if that build was never published):"; echo "$used"; exit 1; }
    echo "WARN: SUFFIX $SUFFIX reused on purpose (ALLOW_SUFFIX_REUSE=1); already bound by:"; echo "$used"
  fi
fi
if [ -z "$choice" ]; then
  choice=$L/logs/compare192/final_choice.json; mkdir -p "$(dirname "$choice")"
  timeout 120 rsync -a -e "$E" $V:$R/logs/compare192/final_choice.json "$choice"
fi
source $HOME/vesuvius-work/env.sh
out=$W/kaggle/stage-$label; post=$W/kaggle/post-$label.json
[ -e "$out" ] && { echo "stage folder exists: $out (choose another label)"; exit 1; }
spec=$(python3 - "$choice" "$DEF" "$post" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
merged = isinstance(c.get("provenance"), dict) and bool(c["provenance"])   # "provenance": null or {} is not merged
post = c.get("postprocess")
if not post:
    if merged:   # no fallback: a merged choice carries the post-processing that ships
        sys.exit("FAIL: a merged choice must carry its post-processing (postprocess is null, missing or empty): merge it "
                 "again with scratch/make_p1_choice.py; the frozen default is never substituted for it")
    print("WARN: the choice has no tuned post-processing; using the frozen default", sys.argv[2], file=sys.stderr)
    post = json.load(open(sys.argv[2]))
json.dump(post, open(sys.argv[3], "w"), indent=2)
print("MIRROR", 1 if c["mirror"] else 0)
print("FUSION", c.get("fusion", "prob"))
print("STEP", c["step"])
cand = c.get("validation_candidate")   # a folder name; missing, null, empty or blank-containing -> "" (the gate fails)
print("CANDIDATE", cand if isinstance(cand, str) and cand and not any(ch.isspace() for ch in cand) else "")
rids = [str(i) for i in c.get("replay_ids", ["3978531923", "2544642863"])]
assert len(rids) == 2, "replay_ids must name two CTs"
print("REPLAY", *rids)
print("PPGRID", str(c.get("postprocess_grid", "unknown")).replace(" ", "_"))
print("MERGED", 1 if merged else 0)
for m in c["models"]:
    print("MODEL", m["dir"], m["fold"], m["checkpoint"], m["weight"], m.get("configuration", "?"))
EOF
)
echo "$spec"
if [ "$(echo "$spec" | awk '$1=="MERGED"{print $2}')" != 1 ] && [ "${ALLOW_UNMERGED:-}" != 1 ]; then
  echo "FAIL: $choice has no provenance (missing, null or empty): merge it with scratch/make_p1_choice.py (or set ALLOW_UNMERGED=1 on purpose)"; exit 1; fi
PYTHONPATH=$F $F/work/metric/venv/bin/python -c "
import json, sys
from nnunet_comparison.sheet_postprocess import PostConfig
PostConfig(**json.load(open(sys.argv[1])))" $post || { echo "FAIL: $post does not load strictly as a PostConfig"; exit 1; }
cand=$(echo "$spec" | awk '$1=="CANDIDATE"{print $2}'); pdir=
rids=$(echo "$spec" | awk '$1=="REPLAY"{print $2, $3}')
if [ -n "$cand" ]; then   # an empty name would resolve to prob/ itself
  for p in "$W/prob/$cand" "$W/prob/vm_$cand"; do [ -d "$p" ] && { pdir=$p; break; }; done
  for i in $rids; do   # replay_match.py at the end rebuilds both replayed masks from <id>.npy
    [ -z "$pdir" ] || [ -s "$pdir/$i.npy" ] || { echo "$pdir lacks $i.npy (replay CT $i)"; pdir=; }
  done
fi
if [ -z "$pdir" ]; then   # the mask check at the end needs it: fail here, before any transfer
  if [ -z "$cand" ]; then
    echo "the choice names no validation_candidate (missing, null or empty): no laptop copy of its validation probabilities"
  else
    echo "no laptop copy of the validation probabilities of $cand with both replay CTs (prob/$cand or prob/vm_$cand; scratch/pull_vm_prob.sh $cand)"
  fi
  [ "${ALLOW_NO_MATCH:-}" = 1 ] || { echo "FAIL: mask check not possible (set ALLOW_NO_MATCH=1 to accept a package without it)"; exit 1; }
  echo "WARN: mask check will not run (ALLOW_NO_MATCH=1)"
fi
models=()
while read -r kind vdir fold ck w cfg <&3; do   # FD 3: ssh/scp inside the loop must not eat the model list
  [ "$kind" = MODEL ] || continue
  case $vdir in
    /mnt/*|/home/*)   # a laptop model folder (e.g. a Colab model pulled to F:), used in place
      { [ -s "$vdir/fold_$fold/$ck" ] && [ -s "$vdir/plans.json" ] && [ -s "$vdir/dataset.json" ]; } \
        || { echo "FAIL: local model folder $vdir lacks plans.json, dataset.json or fold_$fold/$ck"; exit 1; }
      models+=(--model "$vdir:$fold:$ck:$w"); echo "model $(basename "$vdir") ($cfg) $ck weight $w (laptop folder)"; continue ;;
  esac
  src=$vdir/fold_$fold/$ck
  case $ck in /*) src=$ck; ck=$(basename "$ck");; esac
  rtag=$(echo "$vdir" | sed -E 's#.*/(results-[^/]+)/.*#\1#'); run=$(basename "$vdir")
  mdir=$L/models/$rtag/Dataset701_Papyrus/$run; mkdir -p $mdir/fold_$fold
  timeout 300 rsync -a -e "$E" $V:$vdir/plans.json $V:$vdir/dataset.json $mdir/ < /dev/null
  # reuse a cached copy only if its SHA-256 equals the VM file (a scp cut off earlier leaves a partial file)
  if [ -s $SN/$rtag/$ck ] && [ "$(timeout 300 $E $V "sha256sum '$src'" < /dev/null | cut -d' ' -f1)" = "$(sha256sum $SN/$rtag/$ck | cut -d' ' -f1)" ]; then
    echo "have $SN/$rtag/$ck (sha256 matches the VM)"
  else
    timeout 3600 $HOME/vesuvius-work/vm/vm_get.sh "$src" $SN/$rtag < /dev/null
  fi
  ln -sfn $SN/$rtag/$ck $mdir/fold_$fold/$ck
  models+=(--model "$mdir:$fold:$ck:$w")
  echo "model $run ($cfg) $ck weight $w"
done 3<<< "$spec"
[ ${#models[@]} -eq $((2 * $(echo "$spec" | grep -c "^MODEL "))) ] || { echo "FAIL: not every model was staged"; exit 1; }
mirror=$(echo "$spec" | awk '$1=="MIRROR"{print $2}'); step=$(echo "$spec" | awk '$1=="STEP"{print $2}')
mflag=; [ "$mirror" = 1 ] && mflag=--mirror
fusion=$(echo "$spec" | awk '$1=="FUSION"{print $2}')
cd $F
extra=(); [ -n "${CREDIT:-}" ] && extra+=(--credit "$CREDIT"); [ -n "${NOTICE:-}" ] && extra+=(--notice "$NOTICE")
python tools/stage_private_sheet.py build --out $out "${models[@]}" --postprocess $post $mflag --step $step --fusion ${fusion:-prob} --label $label "${extra[@]}"
python tools/stage_private_sheet.py bind --out $out --owner seraphimamvrazis ${SUFFIX:+--suffix $SUFFIX}
mkdir -p $L/replay-$label
if [ "${REPLAY_ON:-vm}" = laptop ]; then   # laptop GPU (the VM GPU is unusable); same cell, network denied, no install
  rep=$W/kaggle/replay-$label; rm -rf $rep; mkdir -p $rep/in/comp/test_images $rep/in/papyrus-surface-inputs $rep/out
  ln -s $out/dataset/vesuvius-sheet-assets.zip $rep/in/papyrus-surface-inputs/
  { echo id; for i in $rids; do echo $i; done; } > $rep/in/comp/test.csv
  for i in $rids; do f=$W/data/val_raw/${i}_img.tif; [ -f $f ] || f=$W/data/val2_raw/${i}_img.tif; cp $f $rep/in/comp/test_images/$i.tif; done
  # never run this script under flock score.lock: the wait below would deadlock. Show who holds the lock, wait <= 15 min
  ino=$(stat -c %i $W/logs/score.lock 2>/dev/null)
  [ -n "$ino" ] && awk -v i=":$ino " 'index($0,i) && $2 != "->" {print "score.lock held by PID " $5}' /proc/locks | sort -u
  flock -w 900 -E 75 $W/logs/score.lock /usr/bin/time -v python tools/stage_private_sheet.py replay --out $out --input $rep/in \
    --output $rep/out --no-install > $rep/replay.log 2>&1 || { rc=$?; [ $rc -eq 75 ] && echo "FAIL: logs/score.lock still held after 15 min: pause the tune (dec5_plan.md) or use the VM"; tail -20 $rep/replay.log; exit 1; }
  tail -3 $rep/replay.log; grep -E 'Elapsed|Maximum resident' $rep/replay.log || true
  cp $rep/out/* $rep/replay.log $L/replay-$label/
else
  timeout 60 $E $V "mkdir -p $R/kaggle-test" < /dev/null
  timeout 3600 rsync -a --delete -e "$E" $out/ $V:$R/kaggle-test/stage-$label/
  timeout 120 rsync -a -e "$E" tools/stage_private_sheet.py $V:$R/kaggle-test/
  timeout 3600 $E $V "cd $R/kaggle-test && rep=replay-$label && rm -rf \$rep && mkdir -p \$rep/in/comp/test_images \$rep/in/papyrus-surface-inputs \$rep/out \
    && ln -s $R/kaggle-test/stage-$label/dataset/vesuvius-sheet-assets.zip \$rep/in/papyrus-surface-inputs/ \
    && { echo id; for i in $rids; do echo \$i; done; } > \$rep/in/comp/test.csv \
    && for i in $rids; do f=$R/data/val_raw/\${i}_img.tif; [ -f \$f ] || f=$R/data/val2_raw/\${i}_img.tif; cp \$f \$rep/in/comp/test_images/\$i.tif || exit 1; done \
    && source $R/env.sh && /usr/bin/time -v python stage_private_sheet.py replay --out stage-$label --input \$rep/in --output \$rep/out --no-install > \$rep/replay.log 2>&1; \
    rc=\$?; tail -3 \$rep/replay.log; grep -E 'Elapsed|Maximum resident' \$rep/replay.log; exit \$rc" < /dev/null
  timeout 600 rsync -a -e "$E" $V:$R/kaggle-test/replay-$label/out/ $V:$R/kaggle-test/replay-$label/replay.log $L/replay-$label/
fi
cd $L/replay-$label && rm -rf masks && mkdir masks && python3 -m zipfile -e submission.zip masks
printf "id,scroll_id,split,image,label\n" > manifest.csv
for i in $rids; do grep "^$i," $HOME/vesuvius-work/data/val_all/manifest.csv >> manifest.csv; done
cd $F && nice -n 5 <project-drive>/work/metric/venv/bin/python -m scrollsurf.evaluate --manifest $L/replay-$label/manifest.csv \
  --predictions $L/replay-$label/masks --output $L/replay-$label/scores --split val
mkdir -p <project-drive>/runs/vm-final/replay-$label
rsync -rt --inplace --exclude='masks/' $L/replay-$label/ <project-drive>/runs/vm-final/replay-$label/
if [ -n "$pdir" ]; then   # label-independent check: replayed masks vs post-processing of the stored validation probabilities
  PYTHONPATH=$F nice -n 5 <project-drive>/work/metric/venv/bin/python $F/tools/replay_match.py --masks $L/replay-$label/masks \
    --prob $pdir --postprocess $post | tee $L/replay-$label/match.txt || true
  cp $L/replay-$label/match.txt <project-drive>/runs/vm-final/replay-$label/
  grep -q "^REPLAY MATCH" $L/replay-$label/match.txt || { echo "FAIL: the replay does not reproduce the validation masks of $cand (match.txt)"; exit 1; }
else   # only with ALLOW_NO_MATCH=1 (gate after the strict post-processing check)
  echo "WARN: mask check not run (ALLOW_NO_MATCH=1): no laptop copy of the validation probabilities of $cand"
fi
PYTHONPATH=$F $F/work/metric/venv/bin/python - $post "$(echo "$spec" | awk '$1=="PPGRID"{print $2}')" <<'PY' | tee $L/replay-$label/shipped_postprocess.txt
import hashlib, json, sys
from nnunet_comparison.sheet_postprocess import PostConfig
d = json.load(open(sys.argv[1])); cfg = PostConfig(**d)
print(f"SHIPPED post-processing: grid {sys.argv[2]}; key {hashlib.sha1(cfg.to_json().encode()).hexdigest()[:16]}; " +
      ", ".join(f"{k}={d[k]}" for k in sorted(d)))
PY
cp $L/replay-$label/shipped_postprocess.txt <project-drive>/runs/vm-final/replay-$label/
echo "replay $label done (CTs $rids): scores in $L/replay-$label/scores"
