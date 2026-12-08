#!/usr/bin/env bash
# eval_loop2.sh RUN_DIR PREFIX [every=25] — eval_loop.sh for another run (e.g. the fine-tune). When RUN_DIR's newest
# training log starts epoch N (N % every == 0; every must be a multiple of the run's save interval), snapshot
# checkpoint_latest to snapshots/PREFIX_epN.pth (all kept), predict the 4 fixed val CTs without TTA and append to
# logs/arms.txt: EVAL (voxel P/R/Dice), EVAL2 (v15, majority x6 + plug table + final dust), EVAL3 (majority x15).
# Exits when the run's END line appears.
source "$(dirname "$0")/../tools/env.sh"; cd "$P"
D=$1; pre=$2; every=${3:-25}; tag=${TAG:-$pre}
S=$W/snapshots; mkdir -p $S; touch $S/evaluated_$pre.txt; base=$(wc -l < $W/logs/arms.txt)
IDS="3924902780 3978531923 1642047701 2813533679"; M=$MONITOR_MANIFEST
score() {  # score <prob dir> <config> <out>
  nice -n 10 $MPY -m nnunet_comparison.score_fixed --prob $1 --manifest $M --config $2 --out $3 --workers 2 2>>$W/logs/eval_score.err \
    | python3 -c "import json,sys; d=json.loads(sys.stdin.read().strip().splitlines()[-1]); print('v15 %.4f topo %.3f sdice %.3f voi %.3f' % (d['mean'], d['topo'], d['sdice'], d['voi']))"
}
while true; do
  L=$(ls -t $D/fold_1/training_log_*.txt 2>/dev/null | head -1)
  n=$( [ -n "$L" ] && grep -oE ": Epoch [0-9]+ *$" "$L" | tail -1 | grep -oE "[0-9]+")
  if [ -n "$n" ] && [ "$n" -gt 0 ] && [ $((n % every)) -eq 0 ] && ! grep -qx "$n" $S/evaluated_$pre.txt; then
    sleep 20; cp $D/fold_1/checkpoint_latest.pth $D/fold_1/snap_ep$n.pth; echo $n >> $S/evaluated_$pre.txt
    [ -s $D/fold_1/checkpoint_latest_ema.pth ] && cp $D/fold_1/checkpoint_latest_ema.pth $S/${pre}_ema_ep$n.pth
    ep=$(python -c "import torch; print(torch.load('$D/fold_1/snap_ep$n.pth', map_location='cpu', weights_only=False)['current_epoch'])")
    out=$W/prob/${pre}_ep$n; rm -rf $out
    python -m nnunet_comparison.sheet_predict --model $D --fold 1 --checkpoint snap_ep$n.pth --manifest $M \
      --split val --ids $IDS --out $out > $W/logs/eval_${pre}_ep$n.log 2>&1
    mv $D/fold_1/snap_ep$n.pth $S/${pre}_ep$n.pth
    pr=$(python -m nnunet_comparison.voxel_pr --prob $out --manifest $M --thresholds 0.5 | python3 -c "import json,sys; d=json.load(sys.stdin)['pooled']['0.5']; print('P %.3f R %.3f Dice %.3f' % (d['precision'], d['recall'], d['dice']))")
    echo "$(date -Is) EVAL $pre ep$n (checkpoint epoch $ep; 4 val CTs, no TTA): $pr" >> $W/logs/arms.txt
    echo "$(date -Is) EVAL2 $pre ep$n (majority x6 + plug table + final dust): $(score $out $P/configs/postprocess/m7_med6_lut_d2k.json $W/post/${pre}_m6_ep$n)" >> $W/logs/arms.txt
    echo "$(date -Is) EVAL3 $pre ep$n (majority x15 + plug table + final dust): $(score $out $P/configs/postprocess/m7_med15_lut_d2k.json $W/post/${pre}_m15_ep$n)" >> $W/logs/arms.txt
    if [ -s $S/${pre}_ema_ep$n.pth ]; then
      out=$W/prob/${pre}_ema_ep$n; rm -rf $out; cp $S/${pre}_ema_ep$n.pth $D/fold_1/snap_ema_ep$n.pth
      python -m nnunet_comparison.sheet_predict --model $D --fold 1 --checkpoint snap_ema_ep$n.pth --manifest $M \
        --split val --ids $IDS --out $out > $W/logs/eval_${pre}_ema_ep$n.log 2>&1
      rm -f $D/fold_1/snap_ema_ep$n.pth
      echo "$(date -Is) EVALEMA $pre ep$n (EMA weights; 4 val CTs, no TTA): x6: $(score $out $P/configs/postprocess/m7_med6_lut_d2k.json $W/post/${pre}_ema_m6_ep$n) | x15: $(score $out $P/configs/postprocess/m7_med15_lut_d2k.json $W/post/${pre}_ema_m15_ep$n)" >> $W/logs/arms.txt
    fi
  fi
  tail -n +$((base+1)) $W/logs/arms.txt | grep -q " END $tag " && exit 0
  sleep 30
done
