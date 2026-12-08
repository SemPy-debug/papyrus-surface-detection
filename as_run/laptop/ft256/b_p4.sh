#!/usr/bin/env bash
# b_p4.sh - package 4's build (logs/decision_bar.md, 5 Dec 20:53, rule R5), run by hand only after the VM's
# logs/arms.txt says "FT256POST VERDICT R4 PASS" (post_ft256.sh; ft256/r4_report.txt). P4 = package 2
# (vm-results/choice_p1.json: avg5_128 fold 1 + ft192 wise50 fold 1, 0.5/0.5, mirroring, step 0.5, key
# a14ee1086b6caec6) with ONE change: the 192^3 slot is ft256 (3d_fullres_256b1, fold 1, its wise50.pth). Steps:
#  1. pull prob/p4_ens_tta (the 22 validation CTs, fold-1 models: none was trained on) -> prob/vm_p4_ens_tta.
#  2. merge (make_p1_choice.py --swap-192-config 3d_fullres_256b1) -> vm-results/choice_p4.json.
#  3. same-as-package-2 check (128^3 member, post-processing, step, mirroring, weights).
#  4. build (SUFFIX p4, registered; a re-push uses p42), detached: logs/build_p4-1206.log. Then, by hand: REPLAY MATCH,
#     prepublish, publish, hosted visible-test run (KAGGLE OUTPUT OK, mirroring on for both members, 0 empty fallbacks,
#     <= 380 s per CT), mask rendered and checked; submission only by the R6 cut-off (Sun 6 Dec 18:00 CET).
set -u
source $HOME/vesuvius-work/env.sh
W=$HOME/vesuvius-work; F=<project-drive>; MPY=$F/work/metric/venv/bin/python
V=$(grep -rhoE "^\s*V=root@[0-9.]+" $W/scratch/*.sh | head -1 | sed -E 's/^\s*V=//')
FA=/root/vesuvius-work/results-ft256/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres_256b1
PC=$W/vm-results/choice_p1.json; OUTC=$W/vm-results/choice_p4.json; CAND=p4_ens_tta; LABEL=p4-1206
log() { echo "$(date +%T) $*"; }
die() { log "FAIL $*"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1
timeout 60 $W/vmssh $V "grep -q 'FT256POST VERDICT R4 PASS' /root/vesuvius-work/logs/arms.txt && test -s $FA/fold_1/wise50.pth" < /dev/null \
  || die "the VM has not logged 'FT256POST VERDICT R4 PASS' (or ft256's wise50.pth is missing)"
[ -s $PC ] && [ -s $W/kaggle/stage-p1-1205/handoff.json ] || die "package 2's choice or stage handoff missing"
[ -e $OUTC ] && die "$OUTC exists (a second try needs a new OUT name)"
[ -d $W/prob/vm_$CAND ] || $W/scratch/pull_vm_prob.sh $CAND vm_$CAND 22 || die "pull of $CAND failed"
[ "$(ls $W/prob/vm_$CAND/*.npy 2>/dev/null | wc -l)" -eq 22 ] || die "prob/vm_$CAND lacks 22 volumes"
(cd $W && PYTHONPATH=$F $MPY scratch/make_p1_choice.py $PC - $OUTC --postprocess-from $PC \
   --swap-192-dir $FA --swap-192-fold 1 --swap-192-config 3d_fullres_256b1 --candidate $CAND) || die "merge refused (message above)"
python3 - $OUTC $PC <<'PY' || die "not package 2 apart from the 192^3 slot: do not build"
import json, sys
c = json.load(open(sys.argv[1])); p = json.load(open(sys.argv[2]))
assert len(c["models"]) == len(p["models"]) == 2, "two members expected"
assert c["models"][0] == p["models"][0], "the 128^3 member differs from package 2's"
m = c["models"][1]
assert (m["configuration"], m["fold"], m["checkpoint"], m["weight"]) == ("3d_fullres_256b1", "1", "wise50.pth", 0.5), m
assert m["dir"].endswith("/results-ft256/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres_256b1"), m["dir"]
for k in ("postprocess", "step", "mirror", "replay_ids"):
    assert c.get(k) == p.get(k), f"{k} differs from package 2's"
print("SAME AS P2 apart from the 192^3 slot:", [(x["configuration"], x["fold"], x["checkpoint"], x["weight"]) for x in c["models"]])
PY
ls -d $W/kaggle/stage-$LABEL 2>/dev/null && die "stage-$LABEL exists"
(cd $W && SUFFIX=p4 setsid nohup vm/build_from_choice.sh $OUTC $LABEL > $W/logs/build_$LABEL.log 2>&1 < /dev/null &)
log "build $LABEL started (SUFFIX p4): logs/build_$LABEL.log; then REPLAY MATCH, member SHA check against stage-p1-1205, prepublish, publish"
