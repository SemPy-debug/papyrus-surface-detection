#!/usr/bin/env bash
# b_ft192all.sh - package B (runbook Step 5b; clarifications 2, 4, 5; written 5 Dec 06:43), run by hand only after
# logs/ft192all_compare.out ends with "VERDICT ft192all ships" (before 13:00). P1 = A = ens_tta (128^3 avg5_128 +
# 192^3 wise50, mirroring, step 0.5): B's candidate is the VM fusion 0.5 / 0.5 of avg5_128_tta and ft192all_wise50_tta
# (128^3 first) on the 9 scroll-44430 CTs; B keeps A's key, step and mirroring (--postprocess-from A's choice; never
# --allow-key-change, --closing-off or --step); replay CTs 2770853879 and 2544642863 (ft192all trained on scroll 53997).
# Steps: fusion on the VM, pull, merge, same-as-A check, then the build (detached; follow logs/build_p1all-1205.log).
set -u
source $HOME/vesuvius-work/env.sh
W=$HOME/vesuvius-work; F=<project-drive>; V=root@<vm-host>
AC=$W/vm-results/choice_p1.json; A=p1-1205; OUTC=$W/vm-results/choice_p1all.json
ALL=ft192all_wise50_tta; M128=avg5_128_tta; CAND=ft192all_ens_rp
MPY=$F/work/metric/venv/bin/python
log() { echo "$(date +%T) $*"; }
die() { log "FAIL $*"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1

tail -1 $W/logs/ft192all_compare.out | grep -q "VERDICT ft192all ships" || die "the last ft192all_compare.out line is not 'VERDICT ft192all ships'"
[ $(date +%H%M) -lt 1300 ] || log "WARNING after 13:00: the verdict line must have existed by 13:00 (clarification 2)"
[ -s $AC ] && [ -s $W/kaggle/stage-$A/handoff.json ] || die "A's choice or stage handoff missing"
[ -e $OUTC ] && die "$OUTC exists (a second try needs a new OUT name)"

# 1. VM fusion (CPU on the VM), 128^3 member first; 9 volumes = the intersection
if [ ! -d $W/prob/vm_$CAND ]; then
  timeout 1800 $W/vmssh $V "source /root/vesuvius-work/env.sh && cd /root/vesuvius-work && ls prob/$ALL/*.npy | wc -l && python -m nnunet_comparison.fuse_probs --out /root/vesuvius-work/prob/$CAND /root/vesuvius-work/prob/$M128:0.5 /root/vesuvius-work/prob/$ALL:0.5" < /dev/null \
    || die "VM fusion failed"
  $W/scratch/pull_vm_prob.sh $CAND vm_$CAND 9 || die "pull of $CAND failed"
fi
[ "$(ls $W/prob/vm_$CAND/*.npy 2>/dev/null | wc -l)" -eq 9 ] || die "prob/vm_$CAND lacks 9 volumes"
log "candidate prob/vm_$CAND: 9 volumes"

# 2. merge: A's choice with ft192all (fold 2, its wise50.pth) in the 192^3 slot
(cd $W && PYTHONPATH=$F $MPY scratch/make_p1_choice.py $AC - $OUTC --postprocess-from $AC \
   --swap-192-dir /root/vesuvius-work/results-ft192all/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres_192 \
   --swap-192-fold 2 --candidate $CAND --replay-ids 2770853879 2544642863) || die "merge refused (message above)"

# 3. same-as-A check (key, step, mirroring = what A's build staged)
r=$(cd $F && PYTHONPATH=$F $MPY - $W/kaggle/stage-$A/handoff.json $OUTC <<'EOF'
import hashlib, json, sys
from nnunet_comparison.sheet_postprocess import PostConfig
r = json.load(open(sys.argv[1]))["recipe"]
c = json.load(open(sys.argv[2]))
key = lambda p: hashlib.sha1(PostConfig(**p).to_json().encode()).hexdigest()[:16] if p else "none"
ka, kx = key(r.get("postprocess")), key(c.get("postprocess"))
diff = [] if kx == ka else [f"key {kx} vs A {ka}"]
if abs(float(c["step"]) - float(r["step"])) > 1e-9:
    diff.append(f"step {c['step']} vs A {r['step']}")
if bool(c["mirror"]) != bool(r["mirror"]):
    diff.append(f"mirroring {bool(c['mirror'])} vs A {bool(r['mirror'])}")
same = [m.get("configuration") for m in c["models"]] == [m.get("configuration") for m in r["models"]]
print(f"key {kx}, step {c['step']}, mirroring {bool(c['mirror'])}, models like A's: {same}")
print("SAME AS A" if not diff and same else "DIFFERS FROM A (" + "; ".join(diff) + ")")
EOF
)
echo "$r"
grep -q "^SAME AS A$" <<<"$r" || die "not the same as A: do not build"

# 4. build (never under score.lock); VM replay beside nothing (ft192all has ended)
ls -d $W/kaggle/stage-p1all-1205 2>/dev/null && die "stage-p1all-1205 exists"
(cd $W && SUFFIX=p1all setsid nohup vm/build_from_choice.sh $OUTC p1all-1205 > $W/logs/build_p1all-1205.log 2>&1 < /dev/null &)
log "build p1all-1205 started (SUFFIX p1all); then: REPLAY MATCH, keys equal to A's (Step 5b), prepublish, publish"
