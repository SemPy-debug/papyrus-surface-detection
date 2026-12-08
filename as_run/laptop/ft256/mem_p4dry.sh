#!/usr/bin/env bash
# mem_p4dry.sh - CC2 addendum: GPU memory of the package-4 notebook cell with a 256^3 member, replayed on the laptop GPU
# (one shard = one GPU, as on each of Kaggle's two 16 GB GPUs). Replays the staged dry-run package (stage-p4dry-1205)
# on its two replay CTs into kaggle/replay-p4dry-1205-laptop and samples nvidia-smi every 0.5 s. The peak memory used
# (CUDA context + PyTorch cache) is an upper bound of what one shard needs; below 15,000 MiB it fits a 16 GB GPU.
set -u
W=$HOME/vesuvius-work; F=<project-drive>; out=$W/kaggle/stage-p4dry-1205; rep=$W/kaggle/replay-p4dry-1205-laptop
[ -s $out/dataset/vesuvius-sheet-assets.zip ] || { echo "FAIL no staged dry-run package"; exit 1; }
rm -rf -- "$rep"; mkdir -p $rep/in/comp/test_images $rep/in/papyrus-surface-inputs $rep/out
ln -s $out/dataset/vesuvius-sheet-assets.zip $rep/in/papyrus-surface-inputs/
rids="3978531923 2544642863"
{ echo id; for i in $rids; do echo $i; done; } > $rep/in/comp/test.csv
for i in $rids; do f=$W/data/val_raw/${i}_img.tif; [ -f $f ] || f=$W/data/val2_raw/${i}_img.tif; cp $f $rep/in/comp/test_images/$i.tif; done
source $W/env.sh; cd $F
( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.5; done ) > $rep/gpu_mem.txt 2>/dev/null &
smp=$!
flock -w 900 $W/logs/score.lock /usr/bin/time -v python tools/stage_private_sheet.py replay --out $out --input $rep/in \
  --output $rep/out --no-install > $rep/replay.log 2>&1; rc=$?
kill $smp
peak=$(sort -n $rep/gpu_mem.txt | tail -1)
echo "replay exit $rc; peak GPU memory used $peak MiB (samples: $(wc -l < $rep/gpu_mem.txt)); $(grep -E 'Elapsed' $rep/replay.log | sed 's/^\s*//')"
grep -E "seconds|empty|mirror" $rep/out/*.json 2>/dev/null | head -5 | cut -c1-200
tail -n 3 $rep/replay.log | cut -c1-200
