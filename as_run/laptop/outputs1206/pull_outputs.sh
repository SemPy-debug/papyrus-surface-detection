#!/usr/bin/env bash
# pull_outputs.sh NAME... - tar a test-kit output folder (or sheetwise) on the VM without the unpacked package (assets),
# the CT links (input), the remade hole-filled labels (labels-closed) and the scorer's scratch (score-work), download it
# with vm/vm_get.sh (SHA-256 compared on both ends) and unpack it into vm-results/outputs1206/.
set -euo pipefail
V=root@<vm-host>; B=/root/vesuvius-work/final-test-1206; L=$HOME/vesuvius-work/vm-results/outputs1206
mkdir -p "$L/tars"
for n in "$@"; do
  timeout 600 "$HOME/vesuvius-work/vmssh" $V "cd $B && mkdir -p /root/vesuvius-work/tmp && tar -cf /root/vesuvius-work/tmp/out1206_$n.tar --exclude=$n/assets --exclude=$n/input --exclude=$n/labels-closed --exclude='*/score-work' --exclude=$n/score-work \$(ls -d $n $n.console.log 2>/dev/null) && ls -la /root/vesuvius-work/tmp/out1206_$n.tar" < /dev/null
  "$HOME/vesuvius-work/vm/vm_get.sh" "/root/vesuvius-work/tmp/out1206_$n.tar" "$L/tars"
  tar -C "$L" -xf "$L/tars/out1206_$n.tar"
  echo "unpacked $n: $(du -sh "$L/$n" | cut -f1)"
done
