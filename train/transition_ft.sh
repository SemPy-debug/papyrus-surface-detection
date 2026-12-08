#!/usr/bin/env bash
# transition_ft.sh — when the 192^3 fine-tune has finished: predict the 22 validation CTs with each candidate and
# compare them with the official metric (majority x15 + plug table + final dust) and the robust paired rule,
# against ft192_final:
#   ft192_best (nnU-Net's pseudo-Dice pick), ft192_avg (weight average of the last 3 fine-tune snapshots + final),
#   wise50 (weights halfway between final128 and ft192_final), ft192_ema (the trainer's EMA), ens_128_192 (probability
#   mean of final128 and ft192_final), ft192_final with mirroring, and final128 itself. Last, the choice is checked
#   against the 128^3 choice of transition_vm.sh, which wins (rollback) if it is better.
# The best accepted single model gets mirroring if that is accepted. Then two inference options that fit the Kaggle
# budget (GPU notebook <= 9 h, ~120 hidden volumes on two T4; measured per 320^3 volume with mirroring: 128^3 model
# 95 s, 192^3 model 158 s) are each tried against the current choice with the same rule:
#   tile step 0.33 (192^3: 64 instead of 27 tiles, ~375 s per volume);
#   the probability mean with the 128^3 model chosen by transition_vm.sh (logs/compare128/base128.txt), both at
#   step 0.5 with the same mirroring (~255 s per volume). The ensemble with step 0.33 would not fit and is not tried.
# Post-processing is then tuned on the winner (grid from logs/tune_grid.txt, default v3), and the choice is written to
# logs/compare192/final_choice.json.
source "$(dirname "$0")/../tools/env.sh"; cd "$P"
D=$W/results-final/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres
FD=$W/results-ft192/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres_192
VAL=$VAL_MANIFEST; CFG=$P/configs/postprocess/m7_med15_lut_d2k.json; C=$W/logs/compare192; mkdir -p $C
log() { echo "$(date -Is) TRANSITION ft $*" >> $W/logs/arms.txt; }
log "armed: waits for the fine-tune's checkpoint_final.pth"
until [ -f $FD/fold_1/checkpoint_final.pth ] && ! pgrep -f "run_training Dataset701_Papyrus 3d_fullres_192 1 -tr" > /dev/null; do sleep 60; done
sleep 30; cp $FD/fold_1/checkpoint_final.pth $W/snapshots/final192.pth
predict() {  # predict <name> <checkpoint file in FD/fold_1> [sheet_predict args]
  local name=$1 ck=$2; shift 2; rm -rf $W/prob/$name
  python -m nnunet_comparison.sheet_predict --model $FD --fold 1 --checkpoint $ck --manifest $VAL --split val \
    --out $W/prob/$name "$@" > $W/logs/predict_$name.log 2>&1 || log "FAIL predict $name (logs/predict_$name.log)"
}
predict128() {  # predict128 <name> <checkpoint file in D/fold_1> [sheet_predict args]
  local name=$1 ck=$2; shift 2; rm -rf $W/prob/$name
  python -m nnunet_comparison.sheet_predict --model $D --fold 1 --checkpoint $ck --manifest $VAL --split val \
    --out $W/prob/$name "$@" > $W/logs/predict_$name.log 2>&1 || log "FAIL predict $name (logs/predict_$name.log)"
}
score() {
  nice -n 5 $MPY -m nnunet_comparison.score_fixed --prob $W/prob/$1 --manifest $VAL --config $CFG --out $W/post/$1_m15 \
    --workers ${SCORE_WORKERS:-8} 2>>$W/logs/score_$1.err | tail -1 > $C/$1.json
  [ -s $C/$1.json ] || log "FAIL score $1 (logs/score_$1.err)"
}
accepted() {  # accepted <current choice> <candidate>: the robust paired rule on their score files
  local out; out=$($MPY -m nnunet_comparison.compare_variants $1=$C/$1.json $2=$C/$2.json 2>&1)
  echo "$out" >> $C/compare_options.txt; log "option: $(echo "$out" | tail -1)"
  echo "$out" | grep -q "^$2: .*ACCEPT"
}
tail3=$(ls -v $W/snapshots/ft192_ep*.pth 2>/dev/null | tail -3 | tr '\n' ' ')
log "fine-tune finished; averaging ${tail3:-no snapshots} + final; predicting candidates on 22 val CTs"
python -m nnunet_comparison.average_checkpoints --out $FD/fold_1/ft192_avg.pth $tail3 $W/snapshots/final192.pth > $W/logs/avg_ft192.log 2>&1 || log "FAIL averaging ft192_avg"
python -m nnunet_comparison.average_checkpoints --out $FD/fold_1/wise50.pth $W/snapshots/final128.pth $W/snapshots/final192.pth > $W/logs/avg_wise50.log 2>&1 || log "FAIL averaging wise50"
predict ft192_final checkpoint_final.pth; predict ft192_best checkpoint_best.pth; predict ft192_avg ft192_avg.pth; predict wise50 wise50.pth
[ -s $FD/fold_1/checkpoint_final_ema.pth ] && predict ft192_ema checkpoint_final_ema.pth   # trainer EMA (SHEET_EMA)
python -m nnunet_comparison.fuse_probs --out $W/prob/ens_128_192 $W/prob/final128:0.5 $W/prob/ft192_final:0.5 > $W/logs/fuse_ens.log 2>&1 || log "FAIL fusing ens_128_192"
(score ft192_final; score ft192_best; score ft192_avg; score wise50; score ens_128_192; [ -d $W/prob/ft192_ema ] && score ft192_ema) &
predict ft192_final_tta checkpoint_final.pth --mirror
wait; score ft192_final_tta
args="ft192_final=$C/ft192_final.json"; for n in ft192_best ft192_avg wise50 ens_128_192 ft192_final_tta; do args="$args $n=$C/$n.json"; done
[ -s $C/ft192_ema.json ] && args="$args ft192_ema=$C/ft192_ema.json"
cmp=$($MPY -m nnunet_comparison.compare_variants $args final128=$W/logs/compare128/final128.json 2>&1)
echo "$cmp" > $C/compare.txt; log "compare (22 val CTs, majority x15 + plug table + final dust): $(echo "$cmp" | tr '\n' ';')"
best=$(echo "$cmp" | python3 -c "
import sys, re
best, bm = 'ft192_final', None
for line in sys.stdin:
    m = re.match(r'(\S+): v15 ([0-9.]+)', line)
    if not m: continue
    name, v = m.group(1), float(m.group(2))
    if name == 'ft192_final': bm = v
    elif name in ('ft192_best', 'ft192_avg', 'wise50', 'ft192_ema') and line.rstrip().endswith('ACCEPT') and v > (bm or 0): best, bm = name, v
print(best)")
ck=checkpoint_final.pth; [ $best = ft192_best ] && ck=checkpoint_best.pth; [ $best = ft192_avg ] && ck=ft192_avg.pth; [ $best = wise50 ] && ck=wise50.pth; [ $best = ft192_ema ] && ck=checkpoint_final_ema.pth
base=$best; mirror=; sfx=
if echo "$cmp" | grep -q "^ft192_final_tta: .*ACCEPT"; then
  mirror=--mirror; sfx=_tta
  [ $best != ft192_final ] && { predict ${best}_tta $ck --mirror; score ${best}_tta; }
  base=${best}_tta
fi
single=$base; step=0.5; members="192:$ck"
log "chosen single model: $best (checkpoint $ck${mirror:+, with mirroring}); trying tile step 0.33 and the 128^3 + 192^3 ensemble"
predict ${base}_s33 $ck $mirror --step 0.33; score ${base}_s33
if accepted $base ${base}_s33; then base=${base}_s33; step=0.33; fi
read b128 ck128 < $C/../compare128/base128.txt 2>/dev/null || { b128=final128; ck128=checkpoint_final.pth; }
m128=${b128%_tta}${sfx}
[ -d $W/prob/$m128 ] || predict128 $m128 $ck128 $mirror
python -m nnunet_comparison.fuse_probs --out $W/prob/ens$sfx $W/prob/$m128:0.5 $W/prob/$single:0.5 > $W/logs/fuse_ens$sfx.log 2>&1 \
  && score ens$sfx || log "FAIL fusing ens$sfx ($m128 + $single)"
if [ -s $C/ens$sfx.json ] && accepted $base ens$sfx; then base=ens$sfx; step=0.5; members="128:$ck128 192:$ck"; fi
# Roll back to the 128^3 choice of transition_vm.sh if it beats everything chosen above (the fine-tune may hurt).
[ -s $C/$b128.json ] || score $b128
if [ -s $C/$b128.json ] && accepted $base $b128; then
  log "ROLLBACK: the 128^3 choice $b128 beats $base"
  base=$b128; step=0.5; members="128:$ck128"; case $b128 in *_tta) mirror=--mirror;; *) mirror=;; esac
fi
GRID=$(cat $W/logs/tune_grid.txt 2>/dev/null || echo v3)   # set from the post-processing studies; read only now
log "final inference choice: $base (models ${members}, step $step${mirror:+, mirroring}); tuning post-processing (grid $GRID)"
nice -n 5 $MPY -m nnunet_comparison.tune_postprocess --prob $W/prob/$base --manifest $VAL --out $W/post/${base}_$GRID \
  --grid $GRID --workers ${TUNE_WORKERS:-12} > $W/logs/tune_$base.log 2>&1 || log "FAIL tuning (logs/tune_$base.log)"
python3 - "$base" "$members" "$step" "${mirror:+1}" "$W/post/${base}_$GRID/best.json" "$D" "$FD" "$GRID" > $C/final_choice.json <<'EOF'
import json, sys
base, members, step, mirror, best, d128, d192, grid = sys.argv[1:9]
dirs = {"128": (d128, "3d_fullres"), "192": (d192, "3d_fullres_192")}
models = [{"dir": dirs[m.split(":")[0]][0], "configuration": dirs[m.split(":")[0]][1], "fold": "1",
           "checkpoint": m.split(":", 1)[1], "weight": 1.0 / len(members.split())} for m in members.split()]
try:
    post = json.load(open(best))
except OSError:
    post = None
print(json.dumps({"validation_candidate": base, "models": models, "mirror": bool(mirror), "step": float(step),
                  "postprocess": post, "postprocess_grid": grid}, indent=2))
EOF
log "TUNED $base grid $GRID (22 CTs): $(tail -c 400 $W/logs/tune_$base.log | tr '\n' ' '); choice in logs/compare192/final_choice.json"
