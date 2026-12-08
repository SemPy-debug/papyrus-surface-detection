#!/usr/bin/env bash
# run_786.sh <trainer> <lambdas> <skel-warmup> [config] — ft192all/run_all.sh with one change: fold 3 of
# splits_final.json (all 786 public volumes: fold 2's 770 cases + the 16 volumes of scroll 44430, ft786/prep786.py).
# Env as run_all.sh (EPOCHS, CONT, COMPILE, INIT_CKPT, LR, TAG, WARMUP, SAVE_EVERY, DA, SHEET_EMA).
source $HOME/vesuvius-work/env.sh; cd $P
cfg=${4:-3d_fullres}; tag=${TAG:-ft786}
export nnUNet_results=$W/results-$tag nnUNet_n_proc_DA=${DA:-12} nnUNet_compile=${COMPILE:-f}
export SHEET_EPOCHS=${EPOCHS:-2000} SHEET_ITERS=250 SHEET_VAL_ITERS=50 SHEET_SAVE_EVERY=${SAVE_EVERY:-10}
export SHEET_PRETRAINED=$W/ssl3d/DKFZ_MAE_ResEncL.pth SHEET_LAMBDAS=$2 SHEET_SKEL_WARMUP=$3
[ -n "$INIT_CKPT" ] && export SHEET_INIT_CKPT=$INIT_CKPT
[ -n "$LR" ] && export SHEET_LR=$LR
export SHEET_WARMUP=${WARMUP:-0}
echo "$(date -Is) START $tag $1 $cfg fold 3 (all 786 cases) lambdas=$2 warmup=$3 epochs=$SHEET_EPOCHS init=${INIT_CKPT:-ssl} lr=${LR:-default} warmup=${WARMUP:-0} ema=${SHEET_EMA:-0} compile=${COMPILE:-f} $CONT" >> $W/logs/arms.txt
python -m nnunetv2.run.run_training Dataset701_Papyrus $cfg 3 -tr $1 -p SheetPlans $CONT >> $W/logs/$tag.log 2>&1; rc=$?
echo "$(date -Is) END $tag exit=$rc" >> $W/logs/arms.txt
