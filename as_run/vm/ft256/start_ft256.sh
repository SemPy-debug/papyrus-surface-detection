#!/usr/bin/env bash
# start_ft256.sh - package 4's 256^3 member (logs/decision_bar.md, 5 Dec 20:53, rule R2): ft192's recipe (vm/start_ft.sh
# + run_final.sh: fold 1 = 757 training volumes, none of the 22 validation volumes; init snapshots/final128.pth; 250
# epochs; LR 0.005; warm-up 10; EMA 0.9998; checkpoint every 5 epochs; compile; 16 workers) with 3d_fullres_256b1
# (256^3 patches, batch 1). Waits for ft786's END (or FAIL) line and for no other training process, refuses to start
# after 2026-12-06 02:00 UTC (03:00 CET), resumes a crash from checkpoint_latest up to 3 times, then writes
# wise50.pth = mean(final128.pth, checkpoint_final.pth), exactly as for ft192. Events: "FT256 ..." lines in logs/arms.txt.
source $HOME/vesuvius-work/env.sh; cd $W
log() { echo "$(date -Is) FT256 $*" >> $W/logs/arms.txt; }
exec 9> $W/logs/start_ft256.lock; flock -n 9 || { echo "start_ft256.sh is already running"; exit 1; }
FA=$W/results-ft256/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres_256b1
DEADLINE=$(date -u -d '2026-12-06T02:00:00Z' +%s)
log "armed: waiting for ft786's END line (start deadline 2026-12-06T02:00Z)"
until grep -qE "FT786 (END|FAIL)" $W/logs/arms.txt; do
  [ $(date -u +%s) -gt $DEADLINE ] && { log "FAIL start deadline passed before ft786 ended: not started"; exit 1; }
  sleep 60
done
while pgrep -f "nnunetv2.run.run_training" > /dev/null; do sleep 30; done
[ $(date -u +%s) -gt $DEADLINE ] && { log "FAIL start deadline passed: not started"; exit 1; }
[ -e $FA/fold_1/checkpoint_latest.pth ] && { log "FAIL results-ft256 already holds a run: not started"; exit 1; }
[ -s $W/snapshots/final128.pth ] || { log "FAIL snapshots/final128.pth missing"; exit 1; }
log "START 256^3 fine-tune, fold 1 (757 volumes), ft192 recipe with 3d_fullres_256b1; init final128.pth $(sha256sum $W/snapshots/final128.pth | cut -c1-16)"
for attempt in 1 2 3 4; do
  cont=; [ $attempt -gt 1 ] && cont=--c
  TAG=ft256 EPOCHS=250 INIT_CKPT=$W/snapshots/final128.pth LR=0.005 WARMUP=10 COMPILE=t SAVE_EVERY=5 DA=16 \
    SHEET_EMA=0.9998 CONT=$cont bash $W/run_final.sh nnUNetTrainerSheetSSL 0,0,0 0 3d_fullres_256b1
  [ -f $FA/fold_1/checkpoint_final.pth ] && break
  [ $attempt -eq 4 ] && { log "FAIL no checkpoint_final.pth after 3 resumes (logs/ft256.log)"; exit 1; }
  log "training stopped without checkpoint_final.pth; resume $attempt of 3 from checkpoint_latest (logs/ft256.log)"
  tail -30 $W/logs/ft256.log > $W/logs/ft256_crash_$attempt.txt 2>/dev/null
  sleep 60
done
cp $FA/fold_1/checkpoint_final.pth $W/snapshots/final256.pth
python -m nnunet_comparison.average_checkpoints --out $FA/fold_1/wise50.pth $W/snapshots/final128.pth \
  $FA/fold_1/checkpoint_final.pth > $W/logs/avg_wise50_256.log 2>&1 \
  || { log "FAIL averaging wise50 for ft256 (logs/avg_wise50_256.log)"; exit 1; }
[ -s $FA/fold_1/wise50.pth ] || { log "FAIL wise50.pth missing in $FA/fold_1"; exit 1; }
log "END wise50 ready: $FA/fold_1/wise50.pth ($(sha256sum $FA/fold_1/wise50.pth | cut -c1-64))"
