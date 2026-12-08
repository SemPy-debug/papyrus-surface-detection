#!/usr/bin/env bash
# start_ft192all.sh — ft192all: the 192^3 fine-tune recipe of start_ft.sh (init snapshots/final128.pth, 3d_fullres_192,
# batch 2, 250 epochs, LR 0.005, warm-up 10, EMA 0.9998, checkpoint every 5 epochs, compile, 16 workers), trained on all
# 770 cases of Dataset701_Papyrus (fold 2 = fold 1's 757 training cases + its 13 validation CTs of scroll 53997).
# Starts when transition_ft.sh has finished its GPU work: its "final inference choice" line (written after the latest
# ft192 start), with no prediction and no ft192 training running, twice a minute apart. Skipped if that choice has no
# 192^3 member, if the member's variant has no ft192all counterpart (ft192_avg), or if it cannot start before FT192ALL_DEADLINE.
# A crashed run is resumed from its last checkpoint (CONT=--c, up to 3 times).
# Afterwards it predicts the 9 validation CTs of scroll 44430, unseen by ft192 and ft192all alike, with the chosen
# checkpoint variant, tile step and mirroring (prob/ft192all_*), for the laptop's paired comparison with ft192.
# Events: "FT192ALL ..." lines in logs/arms.txt.
source "$(dirname "$0")/../../tools/env.sh"; cd "$P"
log() { echo "$(date -Is) FT192ALL $*" >> $W/logs/arms.txt; }
exec 9> $W/logs/start_ft192all.lock; flock -n 9 || { echo "start_ft192all.sh is already running"; exit 1; }
FA=$W/results-ft192all/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres_192
VAL=$VAL_MANIFEST
# As run, the start deadline was 2026-12-05 06:30; FT192ALL_DEADLINE (any date -d string) sets one, default 24 h from now.
deadline=$(date -d "${FT192ALL_DEADLINE:-now + 24 hours}" +%s)
choice_line() {  # the "final inference choice" line written after the latest ft192 start ("START ft192 "), if any
  awk '/ START ft192 /{n = NR} /TRANSITION ft final inference choice: /{if (n && NR > n) l = $0} END{print l}' $W/logs/arms.txt
}
log "armed: waits for transition_ft's final inference choice (GPU work done), then trains on all 770 cases (fold 2)"
ok=0
while :; do
  line=$(choice_line)
  if [ -n "$line" ] && ! pgrep -f "nnunet_comparison.sheet_predict" > /dev/null \
     && ! pgrep -f "run_training Dataset701_Papyrus 3d_fullres_192 1 -tr" > /dev/null; then
    ok=$((ok + 1)); [ $ok -ge 2 ] && break
  else
    ok=0
  fi
  if [ $(date +%s) -gt $deadline ]; then
    log "FAIL no final inference choice from transition_ft before the deadline (or the GPU stayed busy): not started"; exit 1; fi
  sleep 60
done
members=$(echo "$line" | sed -nE 's/.*\(models (.*), step [0-9.]+.*/\1/p')
step=$(echo "$line" | sed -nE 's/.*, step ([0-9.]+).*/\1/p')
mirror=; echo "$line" | grep -q ", mirroring)" && mirror=--mirror
ck=$(echo "$members" | tr ' ' '\n' | sed -n 's/^192://p')
if [ -z "$ck" ] || [ -z "$step" ]; then
  log "the final inference choice has no 192^3 member (models: ${members:-?}, step ${step:-?}): not trained"; exit 0; fi
case $ck in
  checkpoint_final.pth) v=final; v192=ft192_final;;
  checkpoint_final_ema.pth) v=ema; v192=ft192_ema;;
  checkpoint_best.pth) v=best; v192=ft192_best;;
  wise50.pth) v=wise50; v192=wise50;;
  *) log "the chosen 192^3 variant $ck has no ft192all counterpart: not trained"; exit 0;;
esac
sfx=; [ -n "$mirror" ] && sfx=_tta
s33=; [ "$step" != "0.5" ] && s33=_s33
python3 $P/train/ft192all/split_fold2.py >> $W/logs/ft192all_split.log 2>&1 \
  || { log "FAIL adding fold 2 to splits_final.json (logs/ft192all_split.log)"; exit 1; }
log "START chosen 192^3 member $ck (step $step${mirror:+, mirroring}); fine-tune on all 770 cases begins"
for attempt in 1 2 3 4; do
  cont=; [ $attempt -gt 1 ] && cont=--c
  TAG=ft192all EPOCHS=250 INIT_CKPT=$W/snapshots/final128.pth LR=0.005 WARMUP=10 COMPILE=t SAVE_EVERY=5 DA=16 \
    SHEET_EMA=0.9998 CONT=$cont bash $P/train/ft192all/run_all.sh nnUNetTrainerSheetSSL 0,0,0 0 3d_fullres_192
  [ -f $FA/fold_2/checkpoint_final.pth ] && break
  [ $attempt -eq 4 ] && { log "FAIL no checkpoint_final.pth after 3 resumes (logs/ft192all.log)"; exit 1; }
  log "training stopped without checkpoint_final.pth; resume $attempt of 3 from checkpoint_latest (logs/ft192all.log)"
  tail -30 $W/logs/ft192all.log > $W/logs/ft192all_crash_$attempt.txt 2>/dev/null
  sleep 60
done
cp $FA/fold_2/checkpoint_final.pth $W/snapshots/final192all.pth
case $v in
  final) ack=checkpoint_final.pth;;
  ema) ack=checkpoint_final_ema.pth;;
  best) ack=checkpoint_best.pth;;
  wise50) python -m nnunet_comparison.average_checkpoints --out $FA/fold_2/wise50.pth $W/snapshots/final128.pth \
            $FA/fold_2/checkpoint_final.pth > $W/logs/avg_wise50all.log 2>&1 \
            || { log "FAIL averaging wise50 for ft192all (logs/avg_wise50all.log)"; exit 1; }
          ack=wise50.pth;;
esac
[ -s $FA/fold_2/$ack ] || { log "FAIL $ack missing in $FA/fold_2"; exit 1; }
name=ft192all_$v$sfx$s33
ids=$(awk -F, 'NR > 1 && $2 == 44430 {print $1}' $VAL | tr '\n' ' ')
[ $(echo $ids | wc -w) -eq 9 ] || { log "FAIL expected 9 scroll-44430 CTs in $VAL, found $(echo $ids | wc -w)"; exit 1; }
rm -rf $W/prob/$name
python -m nnunet_comparison.sheet_predict --model $FA --fold 2 --checkpoint $ack --manifest $VAL --split val --ids $ids \
  --out $W/prob/$name $mirror --step $step > $W/logs/predict_$name.log 2>&1 \
  || { log "FAIL predict $name (logs/predict_$name.log)"; exit 1; }
log "END predicted the 9 scroll-44430 CTs: prob/$name (counterpart: prob/$v192$sfx$s33, same checkpoint variant, step and mirroring)"
