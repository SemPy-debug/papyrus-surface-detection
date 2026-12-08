#!/usr/bin/env bash
# dry_p4.sh - CC2, the package-4 build path tested before ft256 exists (logs/decision_bar.md, 5 Dec 20:53, rule R5).
# Stand-in for ft256: ft192's wise50.pth relabelled as configuration 3d_fullres_256b1 (same architecture; only the
# checkpoint's init_args.configuration changes), in a 3d_fullres_256b1 results folder with ft192's plans.json (it holds
# 3d_fullres_256b1: 256^3 patches). So the stand-in predicts with 256^3 tiles exactly as ft256 will. Steps:
#  1. VM: stand-in folder results-ft256dry; sheet_predict on the two replay CTs (mirroring, step 0.5); fusion 0.5/0.5
#     with avg5_128_tta (128^3 first) -> prob/p4dry_ens; pull to the laptop.
#  2. merge: package 2's choice (vm-results/choice_p1.json) with the 192^3 slot swapped to the stand-in, configuration
#     3d_fullres_256b1 (make_p1_choice.py --swap-192-config) -> vm-results/choice_p4dry.json.
#  3. build with SUFFIX p4dry (never published): staging, replay of the notebook cell on the VM GPU, official scorer,
#     replay_match.py -> logs/build_p4dry-1205.log (expect REPLAY MATCH). Nothing here is submitted or published.
set -u
source $HOME/vesuvius-work/env.sh
W=$HOME/vesuvius-work; F=<project-drive>; MPY=$F/work/metric/venv/bin/python
V=$(grep -rhoE "^\s*V=root@[0-9.]+" $W/scratch/*.sh | head -1 | sed -E 's/^\s*V=//')
R=/root/vesuvius-work; SRC=$R/results-ft192/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres_192
D=$R/results-ft256dry/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres_256b1
OUTC=$W/vm-results/choice_p4dry.json; IDS="3978531923 2544642863"
log() { echo "$(date +%T) $*"; }
die() { log "FAIL $*"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1
[ -e $OUTC ] && die "$OUTC exists"
if [ ! -d $W/prob/vm_p4dry_ens ]; then
  timeout 2400 $W/vmssh $V "source $R/env.sh && cd $R && mkdir -p $D/fold_1 && cp $SRC/plans.json $SRC/dataset.json $D/ \
    && { [ -s $D/fold_1/wise50.pth ] || python -c \"
import sys, torch
ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
print('stand-in from', sys.argv[1], 'configuration', ck['init_args']['configuration'], '->', '3d_fullres_256b1')
ck['init_args']['configuration'] = '3d_fullres_256b1'
ck['standin_note'] = 'CC2 dry run only: ft192 wise50 weights relabelled as 3d_fullres_256b1'
torch.save(ck, sys.argv[2])\" $SRC/fold_1/wise50.pth $D/fold_1/wise50.pth; } \
    && python -m nnunet_comparison.sheet_predict --model $D --fold 1 --checkpoint wise50.pth --manifest data/val_all/manifest.csv \
         --split val --ids $IDS --out prob/ft256dry_wise50_tta --mirror --step 0.5 > logs/predict_ft256dry.log 2>&1 \
    && python -m nnunet_comparison.fuse_probs --out $R/prob/p4dry_ens $R/prob/avg5_128_tta:0.5 $R/prob/ft256dry_wise50_tta:0.5 \
    && tail -n 2 logs/predict_ft256dry.log && ls prob/p4dry_ens" < /dev/null || die "VM stand-in, prediction or fusion failed (VM logs/predict_ft256dry.log)"
  $W/scratch/pull_vm_prob.sh p4dry_ens vm_p4dry_ens 2 || die "pull of p4dry_ens failed"
fi
[ "$(ls $W/prob/vm_p4dry_ens/*.npy 2>/dev/null | wc -l)" -eq 2 ] || die "prob/vm_p4dry_ens lacks the 2 replay CTs"
(cd $W && PYTHONPATH=$F $MPY scratch/make_p1_choice.py vm-results/choice_p1.json - $OUTC --postprocess-from vm-results/choice_p1.json \
   --swap-192-dir $D --swap-192-fold 1 --swap-192-config 3d_fullres_256b1 --candidate p4dry_ens) || die "merge refused (message above)"
python3 -c "
import json, sys
c = json.load(open(sys.argv[1])); p = json.load(open(sys.argv[2]))
ms = [(m['configuration'], m['fold'], m['checkpoint'], m['weight']) for m in c['models']]
print('models', ms); print('step', c['step'], 'mirror', c['mirror'], 'candidate', c['validation_candidate'])
assert c['models'][0] == p['models'][0], 'the 128^3 member differs from package 2'
assert c['postprocess'] == p['postprocess'] and c['step'] == p['step'] and c['mirror'] == p['mirror']
print('SAME AS P2 apart from the 192^3 slot')" $OUTC $W/vm-results/choice_p1.json || die "not package 2 apart from the swapped slot"
ls -d $W/kaggle/stage-p4dry-1205 2>/dev/null && die "stage-p4dry-1205 exists"
(cd $W && SUFFIX=p4dry setsid nohup vm/build_from_choice.sh $OUTC p4dry-1205 > $W/logs/build_p4dry-1205.log 2>&1 < /dev/null &)
log "build p4dry-1205 started (dry run, never published): logs/build_p4dry-1205.log"
