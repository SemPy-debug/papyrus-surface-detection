#!/usr/bin/env bash
# colab_branch.sh TAG TRAINER [VAR=VAL ...] — a long branch of the VM's main run on Colab (candidate second ensemble
# member and an early look at the fully decayed model): starts from a VM EMA snapshot (INIT), trains EPOCHS epochs with a
# fresh schedule (WARMUP epochs of linear warm-up, then poly decay from LR to 0) and keeps an EMA of the weights
# (SHEET_EMA, default 0.99995 as on the VM). Then it predicts the 22 validation volumes twice: with the final weights
# (prob/p22_arm_TAG, arm log arm_TAG.out) and with the EMA weights (prob/p22_arm_TAGema, arm log arm_TAGema.out); the
# laptop watcher copies and scores each as its own arm. Progress (epoch, epoch time) goes to the arm log every 30 min.
# Env: CFG (3d_fullres), LR, WARMUP (10), EPOCHS, INIT (all required but CFG/WARMUP), EMA (0.99995), DA (12),
# SAVE_EVERY (10: epochs between checkpoints).
# Restartable (colab_resume.sh): nnU-Net always gets --c, so a results folder that already holds a checkpoint (copied
# back from Drive into a new session) continues from it, weights average included; an unreadable checkpoint is set
# aside first (nnU-Net then takes the next one: final, latest, best); with none, training starts from INIT, unless
# REQUIRE_CKPT is set (a restart): then it logs FAIL and stops.
# A resumed checkpoint whose weights average (<name>_ema.pth) is from another epoch is logged as WARN. Training counts
# as done only if nnU-Net wrote a new checkpoint_final.pth (exit status logged otherwise: a resumable 'FAIL training');
# a trainer that reports the same epoch for 60 min before 'Training done.' is stopped as 'FAIL training (stalled ...)'.
tag=$1; trainer=$2; shift 2; CFG=${CFG:-3d_fullres}
export PYTHONPATH=/content/code nnUNet_raw=/content/nn/raw nnUNet_preprocessed=/content/nn/preprocessed
export nnUNet_results=/content/results-arm_$tag nnUNet_n_proc_DA=${DA:-12} nnUNet_compile=t PYTHONUNBUFFERED=1
export SHEET_EPOCHS=${EPOCHS:?EPOCHS} SHEET_ITERS=250 SHEET_VAL_ITERS=50 SHEET_SAVE_EVERY=${SAVE_EVERY:-10} SHEET_LAMBDAS=0,0,0
export SHEET_SKEL_WARMUP=0 SHEET_INIT_CKPT=${INIT:?INIT} SHEET_LR=${LR:?LR} SHEET_WARMUP=${WARMUP:-10} SHEET_EMA=${EMA:-0.99995}
mkdir -p /content/logs /content/prob; L=/content/logs/arm_$tag.out; LE=/content/logs/arm_${tag}ema.out
log() { echo "$(date +%H:%M:%S) $tag $*" >> $L; }
loge() { echo "$(date +%H:%M:%S) ${tag}ema $*" >> $LE; }
[ -s "$SHEET_INIT_CKPT" ] || { log "FAIL no initial checkpoint $SHEET_INIT_CKPT"; exit 1; }
AD=$nnUNet_results/Dataset701_Papyrus/${trainer}__SheetPlans__$CFG; FD=$AD/fold_1
ckpt_epoch() { python -c "import torch, sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['current_epoch'])" "$1" 2>/dev/null; }
ck=""
for c in checkpoint_final.pth checkpoint_latest.pth checkpoint_best.pth; do
  [ -s $FD/$c ] || continue
  e=$(ckpt_epoch $FD/$c) && [ -n "$e" ] && { ck=$c; break; }
  mv $FD/$c $FD/$c.unreadable; log "WARN $c unreadable: set aside, trying the next checkpoint"
done
if [ "$ck" = checkpoint_final.pth ] && [ ! -s $FD/checkpoint_final_ema.pth ] && [ -s $FD/checkpoint_latest_ema.pth ]; then
  cp $FD/checkpoint_latest_ema.pth $FD/checkpoint_final_ema.pth   # copied between the two final writes: nearest average
  log "WARN checkpoint_final_ema.pth missing: using checkpoint_latest_ema.pth"
fi
if [ -z "$ck" ] && [ -n "${REQUIRE_CKPT:-}" ]; then   # a restart must never silently begin again from INIT
  log "FAIL no readable checkpoint to resume from"; loge "FAIL no checkpoint to resume"; exit 1; fi
if [ -n "$ck" ]; then
  ee=$(ckpt_epoch $FD/${ck%.pth}_ema.pth)
  [ "$ee" = "$e" ] || log "WARN ${ck%.pth}_ema.pth is from epoch ${ee:-? (missing or unreadable)}, not $e: the weights average continues from it (or starts again)"
  log "resume $trainer $CFG from $ck (epoch $e of $SHEET_EPOCHS) lr=$SHEET_LR ema=$SHEET_EMA $*"
else log "start $trainer $CFG lr=$SHEET_LR warmup=$SHEET_WARMUP epochs=$SHEET_EPOCHS ema=$SHEET_EMA init=$SHEET_INIT_CKPT $*"; fi
t0=$(date +%s)
env "$@" python -m nnunetv2.run.run_training Dataset701_Papyrus $CFG 1 -tr $trainer -p SheetPlans --c >> /content/logs/train_$tag.log 2>&1 &
tp=$!; last=""; same=0
while kill -0 $tp 2>/dev/null; do
  for i in $(seq 180); do kill -0 $tp 2>/dev/null || break; sleep 10; done
  kill -0 $tp 2>/dev/null || break
  tl=$(ls -t $FD/training_log_*.txt 2>/dev/null | head -1)
  st=$(grep -hE 'Epoch [0-9]+ *$|Epoch time' $tl /dev/null 2>/dev/null | tail -2 | sed -E 's/^[0-9-]+ [0-9:.]+: //' | tr -d '\n')
  log "training at $st"
  ep=$(grep -oE 'Epoch [0-9]+' <<<"$st" | tail -1)
  if [ -n "$ep" ] && [ "$ep" = "$last" ] && ! grep -q "Training done" $tl 2>/dev/null; then same=$((same + 1)); else same=0; last=$ep; fi
  if [ $same -ge 2 ]; then
    log "FAIL training (stalled at $ep for 60 min): stopping the trainer"
    pkill -TERM -P $tp 2>/dev/null; kill -TERM $tp 2>/dev/null; sleep 60; pkill -KILL -P $tp 2>/dev/null; kill -KILL $tp 2>/dev/null; break
  fi
done
wait $tp; rc=$?
if [ ! -s $FD/checkpoint_final.pth ] || [ "$(stat -c %Y $FD/checkpoint_final.pth)" -lt "$t0" ]; then
  log "FAIL training (exit status $rc, no new checkpoint_final)"; loge "FAIL training"; exit 1; fi
grep -q "This split has 757 training and 13 validation cases" /content/logs/train_$tag.log || { log "FAIL wrong split (not 757/13)"; exit 1; }
log "trained"
predict() {  # predict <checkpoint file> <output tag>
  nnUNet_compile=f python -m nnunet_comparison.sheet_predict --model $AD --fold 1 --checkpoint $1 \
    --manifest /content/val_manifest.csv --split val --out /content/prob/p22_arm_$2 > /content/logs/pred_arm_$2.log 2>&1
}
predict checkpoint_final.pth $tag && log "predicted $(ls /content/prob/p22_arm_$tag/*.npy | wc -l) volumes" && log "DONE" || log "FAIL predict"
loge "start EMA weights of $tag"
if [ -s $FD/checkpoint_final_ema.pth ]; then
  loge "trained"
  predict checkpoint_final_ema.pth ${tag}ema && loge "predicted $(ls /content/prob/p22_arm_${tag}ema/*.npy | wc -l) volumes" && loge "DONE" || loge "FAIL predict"
else
  loge "FAIL no checkpoint_final_ema.pth"
fi
