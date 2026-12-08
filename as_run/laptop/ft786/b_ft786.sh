#!/usr/bin/env bash
# b_ft786.sh - package 3 (logs/decision_bar.md, 5 Dec 14:43), run by hand after the VM's logs/arms.txt says
# "FT786 END wise50 ready". P3 = package 1 (vm-results/choice_p1all.json: 128^3 avg5_128 fold 1 + 192^3 ft192all
# wise50 fold 2, 0.5/0.5, mirroring, step 0.5, key a14ee1086b6caec6) with ONE change: the 192^3 slot is ft786 (fold 3,
# its wise50.pth; trained on all 786 public volumes). Steps:
#  1. VM: ft786 wise50 (mirroring, step 0.5) on the 9 scroll-44430 validation CTs. They are IN-SAMPLE for ft786: used
#     only for the replay check (2770853879, 2544642863) and as a sanity check that training did not break (never as
#     evidence of accuracy); VM fusion 0.5/0.5 with avg5_128_tta (128^3 first) -> prob/ft786_ens_rp; pull.
#  2. merge (make_p1_choice.py: package 1's post-processing, step and mirroring; 192^3 swap to ft786 fold 3).
#  3. same-as-package-1 check (key, step, mirroring, model configurations).
#  4. build (SUFFIX p3, registered 5 Dec 14:43), detached: logs/build_p3-1205.log.
# Never under score.lock for the build. Not a submission: that follows the 14:43 rule (P1 - P2 > 0.004).
set -u
source $HOME/vesuvius-work/env.sh
W=$HOME/vesuvius-work; F=<project-drive>
V=$(grep -rhoE "^\s*V=root@[0-9.]+" $W/scratch/*.sh | head -1 | sed -E 's/^\s*V=//')
PC=$W/vm-results/choice_p1all.json; P1=p1all-1205; OUTC=$W/vm-results/choice_p3.json
M786=ft786_wise50_tta; M128=avg5_128_tta; CAND=ft786_ens_rp
FA=/root/vesuvius-work/results-ft786/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres_192
MPY=$F/work/metric/venv/bin/python
log() { echo "$(date +%T) $*"; }
die() { log "FAIL $*"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1

timeout 60 $W/vmssh $V "grep -q 'FT786 END wise50 ready' /root/vesuvius-work/logs/arms.txt && test -s $FA/fold_3/wise50.pth" < /dev/null \
  || die "the VM has not logged 'FT786 END wise50 ready' (or wise50.pth is missing)"
[ -s $PC ] && [ -s $W/kaggle/stage-$P1/handoff.json ] || die "package 1's choice or stage handoff missing"
[ -e $OUTC ] && die "$OUTC exists (a second try needs a new OUT name)"

# 1. VM prediction of the 9 scroll-44430 CTs (in-sample for ft786), fusion, pull
if [ ! -d $W/prob/vm_$CAND ]; then
  timeout 3600 $W/vmssh $V "source /root/vesuvius-work/env.sh && cd /root/vesuvius-work && ids=\$(awk -F, 'NR > 1 && \$2 == 44430 {print \$1}' data/val_all/manifest.csv | tr '\n' ' ') && [ \$(echo \$ids | wc -w) -eq 9 ] && python -m nnunet_comparison.sheet_predict --model $FA --fold 3 --checkpoint wise50.pth --manifest data/val_all/manifest.csv --split val --ids \$ids --out prob/$M786 --mirror --step 0.5 > logs/predict_$M786.log 2>&1 && [ \$(ls prob/$M128/*.npy | wc -l) -ge 22 ] && python -m nnunet_comparison.fuse_probs --out /root/vesuvius-work/prob/$CAND /root/vesuvius-work/prob/$M128:0.5 /root/vesuvius-work/prob/$M786:0.5" < /dev/null \
    || die "VM prediction or fusion failed (VM logs/predict_$M786.log)"
  $W/scratch/pull_vm_prob.sh $CAND vm_$CAND 9 || die "pull of $CAND failed"
fi
[ "$(ls $W/prob/vm_$CAND/*.npy 2>/dev/null | wc -l)" -eq 9 ] || die "prob/vm_$CAND lacks 9 volumes"
log "candidate prob/vm_$CAND: 9 volumes (in-sample for ft786)"

# 2. merge: package 1's choice with ft786 (fold 3, its wise50.pth) in the 192^3 slot
(cd $W && PYTHONPATH=$F $MPY scratch/make_p1_choice.py $PC - $OUTC --postprocess-from $PC \
   --swap-192-dir $FA --swap-192-fold 3 --candidate $CAND --replay-ids 2770853879 2544642863) || die "merge refused (message above)"

# 3. same-as-package-1 check (key, step, mirroring, model configurations = what package 1's build staged)
r=$(cd $F && PYTHONPATH=$F $MPY - $W/kaggle/stage-$P1/handoff.json $OUTC <<'PY'
import hashlib, json, sys
from nnunet_comparison.sheet_postprocess import PostConfig
r = json.load(open(sys.argv[1]))["recipe"]
c = json.load(open(sys.argv[2]))
key = lambda p: hashlib.sha1(PostConfig(**p).to_json().encode()).hexdigest()[:16] if p else "none"
ka, kx = key(r.get("postprocess")), key(c.get("postprocess"))
diff = [] if kx == ka else [f"key {kx} vs P1 {ka}"]
if abs(float(c["step"]) - float(r["step"])) > 1e-9:
    diff.append(f"step {c['step']} vs P1 {r['step']}")
if bool(c["mirror"]) != bool(r["mirror"]):
    diff.append(f"mirroring {bool(c['mirror'])} vs P1 {bool(r['mirror'])}")
same = [m.get("configuration") for m in c["models"]] == [m.get("configuration") for m in r["models"]]
folds = [str(m.get("fold")) for m in c["models"]]
print(f"key {kx}, step {c['step']}, mirroring {bool(c['mirror'])}, models like P1's: {same}, folds {folds}")
print("SAME AS P1" if not diff and same and folds == ["1", "3"] else "DIFFERS FROM P1 (" + "; ".join(diff) + ")")
PY
)
echo "$r"
grep -q "^SAME AS P1$" <<<"$r" || die "not the same as package 1 apart from the 192^3 member: do not build"

# 4. build (never under score.lock)
ls -d $W/kaggle/stage-p3-1205 2>/dev/null && die "stage-p3-1205 exists"
(cd $W && SUFFIX=p3 setsid nohup vm/build_from_choice.sh $OUTC p3-1205 > $W/logs/build_p3-1205.log 2>&1 < /dev/null &)
log "build p3-1205 started (SUFFIX p3); then: REPLAY MATCH, keys equal to package 1's, prepublish, publish"
