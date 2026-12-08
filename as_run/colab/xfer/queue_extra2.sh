#!/usr/bin/env bash
# queue_extra2.sh — after the fine-tune proxies: a long 128^3 branch of the VM's main run (plain trainer), from the VM
# EMA snapshot that the laptop stages as /content/snap/vm_branch_init.pth (its name in branch_init.ready, written only
# after a SHA-256 check): 10-epoch warm-up to learning rate 0.0065 (the VM's rate near epoch 1500 of its 4000-epoch poly
# schedule), poly decay to 0 over 1500 epochs, EMA 0.99995. A candidate second ensemble member and an early look at a
# fully decayed model; about 15 h, inside the session's 24 h limit. Results: arms branch and branchema.
cd /content
for i in $(seq 90); do [ -s /content/snap/branch_init.ready ] && break; sleep 20; done
[ -s /content/snap/branch_init.ready ] || { echo "$(date +%H:%M:%S) branch FAIL no staged initial snapshot after 30 min" >> /content/logs/arm_branch.out; exit 0; }
echo "$(date +%H:%M:%S) branch initial snapshot $(cat /content/snap/branch_init.ready)" >> /content/logs/arm_branch.out
CFG=3d_fullres LR=0.0065 WARMUP=10 EPOCHS=1500 EMA=0.99995 INIT=/content/snap/vm_branch_init.pth \
  bash ./colab_branch.sh branch nnUNetTrainerSheetSSL
