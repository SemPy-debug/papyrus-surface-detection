#!/usr/bin/env bash
# transition_vm.sh — when the 128^3 run has finished (checkpoint_final.pth written and its trainer gone):
#  1. keep final128 (snapshots/final128.pth) and start the 192^3 batch-2 fine-tune at once, with its watchdog and eval loop;
#  2. on the shared GPU predict the 22 validation CTs (13 of scroll 53997 + 9 unsealed of 44430) with the 128^3
#     candidates: final128, avg5_128 (weight average of epochs 3600-4000), nnU-Net's checkpoint_best (all without
#     TTA), then final128 with mirroring;
#  3. score each with the official metric (majority x15 + plug table + final dust) and compare them with the robust
#     paired rule (TRANSITION compare line);
#  4. tune post-processing (grid from logs/tune_grid.txt, default v3) on the accepted candidate (fallback
#     configuration if the fine-tune fails); the chosen candidate is written to logs/compare128/base128.txt.
source "$(dirname "$0")/../tools/env.sh"; cd "$P"
D=$W/results-final/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres
FD=$W/results-ft192/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres_192
VAL=$VAL_MANIFEST; CFG=$P/configs/postprocess/m7_med15_lut_d2k.json; C=$W/logs/compare128; mkdir -p $C
log() { echo "$(date -Is) TRANSITION $*" >> $W/logs/arms.txt; }
log "armed: waits for the 128^3 checkpoint_final.pth, then starts the 192^3 batch-2 fine-tune (250 epochs) and scores the 128^3 candidates"
until [ -f $D/fold_1/checkpoint_final.pth ] && ! pgrep -f "run_training Dataset701_Papyrus 3d_fullres 1 -tr" > /dev/null; do sleep 60; done
sleep 30; cp $D/fold_1/checkpoint_final.pth $W/snapshots/final128.pth
ep=$(python -c "import torch; print(torch.load('$W/snapshots/final128.pth', map_location='cpu', weights_only=False)['current_epoch'])")
log "128^3 run finished (checkpoint epoch $ep); starting the 192^3 batch-2 fine-tune from final128"
pkill -f "eval_loop.sh 100"
cd $W && "$P/train/start_ft.sh"
(setsid nohup "$P/train/watchdog2.sh" ft192 3d_fullres_192 "$P/train/start_ft.sh" < /dev/null > logs/watchdog_ft192.out 2>&1 &)
(setsid nohup "$P/train/eval_loop2.sh" $FD ft192 25 < /dev/null > logs/eval_loop2.out 2>&1 &)
cd $P
predict() {  # predict <name> <checkpoint file in D/fold_1> [sheet_predict args]
  local name=$1 ck=$2; shift 2; rm -rf $W/prob/$name
  python -m nnunet_comparison.sheet_predict --model $D --fold 1 --checkpoint $ck --manifest $VAL --split val \
    --out $W/prob/$name "$@" > $W/logs/predict_$name.log 2>&1 || log "FAIL predict $name (logs/predict_$name.log)"
}
score() {  # score <name>: official v15 on the 22 CTs with the fixed post-processing
  nice -n 5 $MPY -m nnunet_comparison.score_fixed --prob $W/prob/$1 --manifest $VAL --config $CFG --out $W/post/$1_m15 \
    --workers ${SCORE_WORKERS:-4} 2>>$W/logs/score_$1.err | tail -1 > $C/$1.json
  [ -s $C/$1.json ] || log "FAIL score $1 (logs/score_$1.err)"
}
python -m nnunet_comparison.average_checkpoints --out $D/fold_1/avg5_128.pth $W/snapshots/ep3600.pth $W/snapshots/ep3700.pth \
  $W/snapshots/ep3800.pth $W/snapshots/ep3900.pth $W/snapshots/final128.pth > $W/logs/avg5_128.log 2>&1 \
  || log "FAIL averaging (logs/avg5_128.log)"
predict final128 checkpoint_final.pth; predict avg5_128 avg5_128.pth; predict best128 checkpoint_best.pth
[ -s $D/fold_1/checkpoint_final_ema.pth ] && predict ema128 checkpoint_final_ema.pth   # trainer EMA (SHEET_EMA, from epoch 530)
grep -q "Epoch 1 *$" $FD/fold_1/training_log_*.txt 2>/dev/null && log "fine-tune running" || log "WARN fine-tune not yet at epoch 1 (logs/ft192.log)"
log "predicted 22 val CTs without TTA (final128, avg5_128, best128); scoring while predicting with mirroring"
(score final128; score avg5_128; score best128; [ -d $W/prob/ema128 ] && score ema128) &
predict final128_tta checkpoint_final.pth --mirror
wait; score final128_tta
ema=; [ -s $C/ema128.json ] && ema="ema128=$C/ema128.json"
cmp=$($MPY -m nnunet_comparison.compare_variants final128=$C/final128.json avg5_128=$C/avg5_128.json best128=$C/best128.json $ema final128_tta=$C/final128_tta.json 2>&1)
echo "$cmp" > $C/compare.txt; log "compare (22 val CTs, majority x15 + plug table + final dust): $(echo "$cmp" | tr '\n' ';')"
# the base model: final128, or the accepted weight average with the higher mean (avg5_128, ema128)
base=$(echo "$cmp" | python3 -c "
import re, sys
best, bm = 'final128', -1.0
for line in sys.stdin:
    m = re.match(r'(\S+): v15 ([0-9.]+)', line)
    if m and m.group(1) in ('avg5_128', 'ema128') and line.rstrip().endswith('ACCEPT') and float(m.group(2)) > bm:
        best, bm = m.group(1), float(m.group(2))
print(best)")
ck=checkpoint_final.pth; [ $base = avg5_128 ] && ck=avg5_128.pth; [ $base = ema128 ] && ck=checkpoint_final_ema.pth
if echo "$cmp" | grep -q "^final128_tta: .*ACCEPT"; then
  [ $base != final128 ] && predict ${base}_tta $ck --mirror; base=${base}_tta
fi
echo "$base $ck" > $C/base128.txt   # read by transition_ft.sh for the 128^3 + 192^3 ensemble candidate
GRID=$(cat $W/logs/tune_grid.txt 2>/dev/null || echo v3)   # set from the post-processing studies; read only now
log "tuning post-processing (grid $GRID) on $base"
nice -n 19 $MPY -m nnunet_comparison.tune_postprocess --prob $W/prob/$base --manifest $VAL --out $W/post/${base}_$GRID \
  --grid $GRID --workers ${TUNE_WORKERS:-4} > $W/logs/tune_$base.log 2>&1 || log "FAIL tuning (logs/tune_$base.log)"
log "TUNED $base grid $GRID (22 CTs): $(tail -c 400 $W/logs/tune_$base.log | tr '\n' ' ')"
