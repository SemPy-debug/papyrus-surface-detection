#!/usr/bin/env bash
# start_resume.sh — continue the laptop's fold-1 run (checkpoint_latest = after 230 epochs) on the A100.
# Identical trainer, plans, split, loss, warm-up, compile and save cadence; only the epoch budget (EPOCHS, poly decay
# end point) and the number of augmentation workers (DA; 22 cores here) differ from the laptop launch.
cd $HOME/vesuvius-work
# From epoch ~520 on: SHEET_EMA keeps an exponential moving average of the weights (checkpoint_*_ema.pth) without
# changing the optimisation; the averaged ep300/400/500 weights scored +0.009 v15 over the single ep500 snapshot.
TAG=final EPOCHS=${EPOCHS:-4000} COMPILE=t WARMUP=30 SAVE_EVERY=10 DA=${DA:-16} CONT=--c SHEET_EMA=${SHEET_EMA:-0.99995} \
  setsid nohup ./run_final.sh nnUNetTrainerSheetSSL 0,0,0 0 3d_fullres < /dev/null > /dev/null 2>&1 &
echo "launched resume pid $!"
