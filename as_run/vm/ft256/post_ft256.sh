#!/usr/bin/env bash
# post_ft256.sh - package 4's local measurement and breakage screen (logs/decision_bar.md, 5 Dec 20:53, rules R3-R4).
# Needs "FT256 END wise50 ready". ft256 wise50 predicts the 22 validation CTs (mirroring, step 0.5; the 256^3 tile size
# comes from the model's configuration) -> prob/ft256_wise50_tta; P4 = avg5_128_tta 0.5 + ft256_wise50_tta 0.5 ->
# prob/p4_ens_tta; P2 as shipped (prob/ens_tta) and P4 both get P2's frozen post-processing (kaggle/post-p1-1205.json,
# key a14ee1086b6caec6) and the official v15 scorer on val_minfix (primary), val_closed and raw labels; r4_verdict.py
# prints the R3 numbers and the R4 verdict into ft256/r4_report.txt. Events: "FT256POST ..." lines in logs/arms.txt.
set -u
R=/root/vesuvius-work; source $R/env.sh; cd $R
log() { echo "$(date -Is) FT256POST $*" >> $R/logs/arms.txt; }
FA=$R/results-ft256/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres_256b1
MPY=$R/metric/venv/bin/python; CFG=$R/kaggle/post-p1-1205.json; S=$R/scratch-1205; O=$R/post/p4-1206
grep -q "FT256 END wise50 ready" logs/arms.txt && [ -s $FA/fold_1/wise50.pth ] || { log "FAIL ft256 wise50 not ready"; exit 1; }
log "START local measurement (R3)"
if [ $(ls prob/ft256_wise50_tta/*.npy 2>/dev/null | wc -l) -ne 22 ]; then
  python -m nnunet_comparison.sheet_predict --model $FA --fold 1 --checkpoint wise50.pth --manifest $S/man_raw.csv \
    --split val --out prob/ft256_wise50_tta --mirror --step 0.5 > logs/predict_ft256_wise50_tta.log 2>&1 \
    || { log "FAIL prediction (logs/predict_ft256_wise50_tta.log)"; exit 1; }
fi
[ $(ls prob/ft256_wise50_tta/*.npy 2>/dev/null | wc -l) -eq 22 ] || { log "FAIL prob/ft256_wise50_tta lacks 22 volumes"; exit 1; }
log "predicted the 22 validation CTs: prob/ft256_wise50_tta"
python -m nnunet_comparison.fuse_probs --out $R/prob/p4_ens_tta $R/prob/avg5_128_tta:0.5 $R/prob/ft256_wise50_tta:0.5 \
  > logs/fuse_p4.log 2>&1 || { log "FAIL fusion (logs/fuse_p4.log)"; exit 1; }
[ $(ls prob/p4_ens_tta/*.npy 2>/dev/null | wc -l) -eq 22 ] || { log "FAIL prob/p4_ens_tta lacks 22 volumes"; exit 1; }
for L in minfix closed raw; do
  for n in ens_tta p4_ens_tta; do
    $MPY -m nnunet_comparison.score_fixed --prob prob/$n --manifest $S/man_$L.csv --config $CFG --out $O/${n}_$L \
      --workers 8 > /dev/null 2>> logs/score_p4.err || { log "FAIL scoring $n ($L labels; logs/score_p4.err)"; exit 1; }
  done
done
$MPY $R/ft256/r4_verdict.py $O $S/man_raw.csv > $R/ft256/r4_report.txt 2>&1 || { log "FAIL r4_verdict.py (ft256/r4_report.txt)"; exit 1; }
log "$(grep '^VERDICT' $R/ft256/r4_report.txt)"
