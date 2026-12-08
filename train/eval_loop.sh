#!/usr/bin/env bash
# eval_loop.sh [every=100] — VM version of the laptop's eval_loop.sh + eval_extra.sh. When the final run starts epoch N
# (N % every == 0): snapshot checkpoint_latest (= weights after N epochs) to snapshots/epN.pth (all kept), predict the
# same 4 val CTs without TTA, and append to logs/arms.txt
#   EVAL  : voxel P/R/Dice + official v15 with hysteresis 0.5/0.3, dust 2000, plug         (M7 same CTs 0.6585)
#   EVAL2 : official v15 with majority x6 + 1st-place plug table + final dust              (M7 same CTs 0.6790)
#   EVAL3 : official v15 with majority x15 + plug table + final dust (robust choice on M7)
#   EVALEMA: the same 4 CTs from the trainer's EMA weights (checkpoint_latest_ema.pth, SHEET_EMA), x6 and x15
source "$(dirname "$0")/../tools/env.sh"; cd "$P"
every=${1:-100}
D=$W/results-final/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres
S=$W/snapshots; mkdir -p $S; touch $S/evaluated.txt
IDS="3924902780 3978531923 1642047701 2813533679"; M=$MONITOR_MANIFEST
score() {  # score <prob dir> <config> <out>
  nice -n 10 $MPY -m nnunet_comparison.score_fixed --prob $1 --manifest $M --config $2 --out $3 --workers 2 2>>$W/logs/eval_score.err \
    | python3 -c "import json,sys; d=json.loads(sys.stdin.read().strip().splitlines()[-1]); print('v15 %.4f topo %.3f sdice %.3f voi %.3f' % (d['mean'], d['topo'], d['sdice'], d['voi']))"
}
while true; do
  L=$(ls -t $D/fold_1/training_log_*.txt 2>/dev/null | head -1)
  n=$(grep -oE ": Epoch [0-9]+ *$" "$L" 2>/dev/null | tail -1 | grep -oE "[0-9]+")
  if [ -n "$n" ] && [ "$n" -gt 0 ] && [ $((n % every)) -eq 0 ] && ! grep -qx "$n" $S/evaluated.txt; then
    sleep 20; cp $D/fold_1/checkpoint_latest.pth $D/fold_1/snap_ep$n.pth; echo $n >> $S/evaluated.txt
    [ -s $D/fold_1/checkpoint_latest_ema.pth ] && cp $D/fold_1/checkpoint_latest_ema.pth $S/ema_ep$n.pth
    out=$W/prob/final_ep$n; rm -rf $out
    python -m nnunet_comparison.sheet_predict --model $D --fold 1 --checkpoint snap_ep$n.pth --manifest $M \
      --split val --ids $IDS --out $out > $W/logs/eval_ep$n.log 2>&1
    mv $D/fold_1/snap_ep$n.pth $S/ep$n.pth
    pr=$(python -m nnunet_comparison.voxel_pr --prob $out --manifest $M --thresholds 0.5 | python3 -c "import json,sys; d=json.load(sys.stdin)['pooled']['0.5']; print('P %.3f R %.3f Dice %.3f' % (d['precision'], d['recall'], d['dice']))")
    echo "$(date -Is) EVAL final ep$n (4 val CTs, no TTA; M7 same CTs v15 0.6585): $pr | $(score $out $P/configs/postprocess/m7_best_cfg.json $W/post/final_ep$n)" >> $W/logs/arms.txt
    echo "$(date -Is) EVAL2 final ep$n (4 val CTs, majority x6 + plug table + final dust; M7 same CTs v15 0.6790): $(score $out $P/configs/postprocess/m7_med6_lut_d2k.json $W/post/final_lut_ep$n)" >> $W/logs/arms.txt
    echo "$(date -Is) EVAL3 final ep$n (4 val CTs, majority x15 + plug table + final dust): $(score $out $P/configs/postprocess/m7_med15_lut_d2k.json $W/post/final_m15_ep$n)" >> $W/logs/arms.txt
    if [ -s $S/ema_ep$n.pth ]; then
      out=$W/prob/ema_ep$n; rm -rf $out; cp $S/ema_ep$n.pth $D/fold_1/snap_ema_ep$n.pth
      python -m nnunet_comparison.sheet_predict --model $D --fold 1 --checkpoint snap_ema_ep$n.pth --manifest $M \
        --split val --ids $IDS --out $out > $W/logs/eval_ema_ep$n.log 2>&1
      rm -f $D/fold_1/snap_ema_ep$n.pth
      pr=$(python -m nnunet_comparison.voxel_pr --prob $out --manifest $M --thresholds 0.5 | python3 -c "import json,sys; d=json.load(sys.stdin)['pooled']['0.5']; print('P %.3f R %.3f Dice %.3f' % (d['precision'], d['recall'], d['dice']))")
      echo "$(date -Is) EVALEMA final ep$n (EMA weights; 4 val CTs, no TTA): $pr | x6: $(score $out $P/configs/postprocess/m7_med6_lut_d2k.json $W/post/ema_m6_ep$n) | x15: $(score $out $P/configs/postprocess/m7_med15_lut_d2k.json $W/post/ema_m15_ep$n)" >> $W/logs/arms.txt
    fi
  fi
  sleep 30
done
