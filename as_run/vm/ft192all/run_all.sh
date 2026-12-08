#!/usr/bin/env bash
# run_all.sh <trainer> <lambdas> <skel-warmup> [config] — run_final.sh on fold 2 of splits_final.json: all 770 cases
# preprocessed on this VM (757 training + the 13 validation CTs of scroll 53997; the 9 validation and 7 sealed CTs of
# scroll 44430 are not on this VM and stay unseen). Env as run_final.sh (EPOCHS, CONT, COMPILE, INIT_CKPT, LR, TAG, ...).
source $HOME/vesuvius-work/env.sh; cd $P
cfg=${4:-3d_fullres}; tag=${TAG:-all}
export nnUNet_results=$W/results-$tag nnUNet_n_proc_DA=${DA:-12} nnUNet_compile=${COMPILE:-f}
export SHEET_EPOCHS=${EPOCHS:-2000} SHEET_ITERS=250 SHEET_VAL_ITERS=50 SHEET_SAVE_EVERY=${SAVE_EVERY:-10}
export SHEET_PRETRAINED=$W/ssl3d/DKFZ_MAE_ResEncL.pth SHEET_LAMBDAS=$2 SHEET_SKEL_WARMUP=$3
[ -n "$INIT_CKPT" ] && export SHEET_INIT_CKPT=$INIT_CKPT
[ -n "$LR" ] && export SHEET_LR=$LR
export SHEET_WARMUP=${WARMUP:-0}
echo "$(date -Is) START $tag $1 $cfg fold 2 (all 770 cases) lambdas=$2 warmup=$3 epochs=$SHEET_EPOCHS init=${INIT_CKPT:-ssl} lr=${LR:-default} warmup=${WARMUP:-0} ema=${SHEET_EMA:-0} compile=${COMPILE:-f} $CONT" >> $W/logs/arms.txt
python -m nnunetv2.run.run_training Dataset701_Papyrus $cfg 2 -tr $1 -p SheetPlans $CONT >> $W/logs/$tag.log 2>&1; rc=$?
echo "$(date -Is) END $tag exit=$rc" >> $W/logs/arms.txt
