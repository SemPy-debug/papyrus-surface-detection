#!/usr/bin/env bash
# start_main.sh — the 128^3 main run (fold 1, 757 train / 13 val; nnUNetTrainerSheetSSL, SheetPlans 3d_fullres, batch 2):
# 4000-epoch poly schedule after 30 warm-up epochs, torch.compile, a checkpoint every 10 epochs, 16 augmentation workers.
# CONT=--c continues from checkpoint_latest (as the A100 run did after the laptop's first 230 epochs). The as-run
# history (shorter laptop schedules for epochs 0-230, EMA switched on at epoch 530) is in as_run/README.md.
source "$(dirname "$0")/../tools/env.sh"; cd "$W"
# SHEET_EMA keeps an exponential moving average of the weights (checkpoint_*_ema.pth) without changing the
# optimisation. As run it was switched on at epoch 530, after the averaged ep300/400/500 weights had scored +0.009 v15
# over the single ep500 snapshot; SHEET_EMA=0 (off) matches the run's first 530 epochs.
TAG=final EPOCHS=${EPOCHS:-4000} COMPILE=t WARMUP=30 SAVE_EVERY=10 DA=${DA:-16} CONT=${CONT:-} SHEET_EMA=${SHEET_EMA:-0.99995} \
  setsid nohup "$P/train/run_final.sh" nnUNetTrainerSheetSSL 0,0,0 0 3d_fullres < /dev/null > /dev/null 2>&1 &
echo "launched main run pid $!"
