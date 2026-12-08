#!/usr/bin/env bash
# run_final.sh <trainer> <lambdas> <skel-warmup> [config]   — full-data run on fold 1 (757 train / 13 val).
# Env: EPOCHS (2000), CONT=--c to resume, COMPILE (f), INIT_CKPT, LR, TAG (results suffix).
source $HOME/vesuvius-work/env.sh; cd $P
cfg=${4:-3d_fullres}; tag=${TAG:-final}
export nnUNet_results=$W/results-$tag nnUNet_n_proc_DA=${DA:-12} nnUNet_compile=${COMPILE:-f}
export SHEET_EPOCHS=${EPOCHS:-2000} SHEET_ITERS=250 SHEET_VAL_ITERS=50 SHEET_SAVE_EVERY=${SAVE_EVERY:-10}
export SHEET_PRETRAINED=$W/ssl3d/DKFZ_MAE_ResEncL.pth SHEET_LAMBDAS=$2 SHEET_SKEL_WARMUP=$3
[ -n "$INIT_CKPT" ] && export SHEET_INIT_CKPT=$INIT_CKPT
[ -n "$LR" ] && export SHEET_LR=$LR
export SHEET_WARMUP=${WARMUP:-0}
echo "$(date -Is) START $tag $1 $cfg lambdas=$2 warmup=$3 epochs=$SHEET_EPOCHS init=${INIT_CKPT:-ssl} lr=${LR:-default} warmup=${WARMUP:-0} compile=${COMPILE:-f} $CONT" >> $W/logs/arms.txt
python -m nnunetv2.run.run_training Dataset701_Papyrus $cfg 1 -tr $1 -p SheetPlans $CONT >> $W/logs/$tag.log 2>&1; rc=$?
echo "$(date -Is) END $tag exit=$rc" >> $W/logs/arms.txt
