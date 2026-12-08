#!/usr/bin/env bash
# start_ft786.sh — package 3's 192^3 member (logs/decision_bar.md, 5 Dec 14:43): the ft192all recipe of
# ft192all/start_ft192all.sh unchanged (init snapshots/final128.pth, 3d_fullres_192, batch 2, 250 epochs, LR 0.005,
# warm-up 10, EMA 0.9998, checkpoint every 5 epochs, compile, 16 workers) on all 786 public volumes: fold 3 = fold 2's
# 770 cases + the 16 volumes of scroll 44430 (9 validation + 7 sealed, the latter added after the sealed audit).
# A crashed run is resumed from its last checkpoint (CONT=--c, up to 3 times). Afterwards wise50.pth = the mean of
# final128.pth and checkpoint_final.pth, exactly as for ft192all. No prediction here: package 3 is built from the laptop.
# Events: "FT786 ..." lines in logs/arms.txt.
source $HOME/vesuvius-work/env.sh; cd $P
log() { echo "$(date -Is) FT786 $*" >> $W/logs/arms.txt; }
exec 9> $W/logs/start_ft786.lock; flock -n 9 || { echo "start_ft786.sh is already running"; exit 1; }
FA=$W/results-ft786/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres_192
python3 - <<'PY' || { log "FAIL fold 3 of splits_final.json is not the 786-case fold"; exit 1; }
import json, os
from pathlib import Path
b = Path(os.environ["nnUNet_preprocessed"]) / "Dataset701_Papyrus"
s = json.loads((b / "splits_final.json").read_text())
assert len(s) == 4 and len(s[3]["train"]) == 786 and len(s[3]["val"]) == 13, [(len(x["train"]), len(x["val"])) for x in s]
cases = {n[:-4] for n in os.listdir(b / "PapyrusPlans_3d_fullres") if n.endswith(".pkl")}
assert set(s[3]["train"]) == cases, (len(cases), len(s[3]["train"]))
PY
log "START fine-tune on all 786 cases (fold 3; ft192all recipe)"
for attempt in 1 2 3 4; do
  cont=; [ $attempt -gt 1 ] && cont=--c
  TAG=ft786 EPOCHS=250 INIT_CKPT=$W/snapshots/final128.pth LR=0.005 WARMUP=10 COMPILE=t SAVE_EVERY=5 DA=16 \
    SHEET_EMA=0.9998 CONT=$cont bash $W/ft786/run_786.sh nnUNetTrainerSheetSSL 0,0,0 0 3d_fullres_192
  [ -f $FA/fold_3/checkpoint_final.pth ] && break
  [ $attempt -eq 4 ] && { log "FAIL no checkpoint_final.pth after 3 resumes (logs/ft786.log)"; exit 1; }
  log "training stopped without checkpoint_final.pth; resume $attempt of 3 from checkpoint_latest (logs/ft786.log)"
  tail -30 $W/logs/ft786.log > $W/logs/ft786_crash_$attempt.txt 2>/dev/null
  sleep 60
done
cp $FA/fold_3/checkpoint_final.pth $W/snapshots/final192_786.pth
python -m nnunet_comparison.average_checkpoints --out $FA/fold_3/wise50.pth $W/snapshots/final128.pth \
  $FA/fold_3/checkpoint_final.pth > $W/logs/avg_wise50_786.log 2>&1 \
  || { log "FAIL averaging wise50 for ft786 (logs/avg_wise50_786.log)"; exit 1; }
[ -s $FA/fold_3/wise50.pth ] || { log "FAIL wise50.pth missing in $FA/fold_3"; exit 1; }
log "END wise50 ready: $FA/fold_3/wise50.pth ($(sha256sum $FA/fold_3/wise50.pth | cut -c1-64))"
