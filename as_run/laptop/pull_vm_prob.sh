#!/usr/bin/env bash
# pull_vm_prob.sh VM_NAME [LOCAL_NAME] [N] — copy a VM prediction folder (/root/vesuvius-work/prob/VM_NAME: <id>.npy float16
# probabilities + <id>.json) to the laptop as prob/LOCAL_NAME (default vm_VM_NAME): zstd tar on the VM, Windows scp to
# F: with SHA-256 compared on both ends (vm_get.sh), extracted to the WSL disk, then N (default 22) volumes checked.
# One pull per LOCAL_NAME at a time (flock prob/.pull_LOCAL_NAME.lock); a folder that is already complete exits 0, so
# p1_early.sh, overnight_eval.sh and ft192all_compare.sh can ask for the same folder at once. Temporary names carry the PID.
set -euo pipefail
source $HOME/vesuvius-work/env.sh
n=${1:?usage: pull_vm_prob.sh VM_NAME [LOCAL_NAME] [N]}; ln=${2:-vm_$n}; want=${3:-22}
V=root@<vm-host>; R=/root/vesuvius-work; T=<project-drive>/runs/vm-prob
tf=prob_${n}_$$.tar.zst; x=$W/prob/.x_${ln}_$$
exec 8> $W/prob/.pull_$ln.lock; flock 8
if [ -e $W/prob/$ln ]; then
  [ $(ls $W/prob/$ln/*.npy 2>/dev/null | wc -l) -ge $want ] && { echo "prob/$ln already complete"; exit 0; }
  echo "prob/$ln exists but is incomplete"; exit 1
fi
trap 'rm -rf "$x" "$T/$tf"; timeout 300 $W/vmssh $V "rm -f $R/tmp/$tf" < /dev/null > /dev/null 2>&1 || true' EXIT
timeout 1800 $W/vmssh $V "set -e; mkdir -p $R/tmp; cd $R/prob; test \$(ls $n/*.npy | wc -l) -ge $want; tar -cf - $n | zstd -q -T0 -3 -f -o $R/tmp/$tf" < /dev/null
timeout 3600 $W/vm/vm_get.sh $R/tmp/$tf $T
mkdir -p $x
zstd -dc $T/$tf | tar -xf - -C $x
got=$(ls $x/$n/*.npy | wc -l); [ $got -ge $want ] || { echo "only $got volumes in prob/$ln"; exit 1; }
mv -T $x/$n $W/prob/$ln
echo "pulled prob/$ln ($got volumes)"
