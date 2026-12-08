#!/usr/bin/env bash
# overnight_eval.sh — prepares the 5 Dec morning comparison so the pre-registered rules (logs/decision_bar.md) can be
# applied at once. Every step runs as soon as its inputs exist; waiting ends at 12:00 on 5 Dec.
#  a. Colab EMA predictions p22_colab_ft256bema and p22_colab_ft192cema (copied by the watchers): score4.sh (x15 and x6,
#     raw and hole-filled labels; the watcher's raw-label scores are kept).
#  b. VM: once transition_ft.sh has scored its candidates ("chosen single model" in the VM's logs/arms.txt), pull the
#     no-mirroring prediction ft192_ema (pull_vm_prob.sh, 3 tries) and score it the same way. (4 Dec 19:00: ft192_final,
#     final128 and ema128 are no longer pulled here: no comparison below uses them since ft256b was dropped, and their
#     ~70 min of score.lock would delay the ft192c A/B and package 1's tuning. Pull them by hand after the freeze.)
#  c. Fusions of ft192_ema with ft256bema, 0.5/0.5, probability and log-odds means, scored the same way.
#  d. Paired comparisons for the rules (compare_dirs) in logs/overnight_eval.out: the ft192c A/B against ft192 (EMA),
#     ft256b against ft192 (EMA), each fusion against the better single model, log-odds against probability fusion.
source $HOME/vesuvius-work/env.sh; cd <project-drive>; export PYTHONPATH=<project-drive>
MPY=<project-drive>/work/metric/venv/bin/python; O=$W/logs/overnight_eval.out; V=root@<vm-host>
log() { echo "$(date '+%d %H:%M:%S') $*" >> $O; }
END=$(date -d 'tomorrow 12:00' +%s); [ $(date +%H) -lt 6 ] && END=$(date -d 'today 12:00' +%s)
CFGS="m7_med15_lut_d2k m7_med6_lut_d2k"
have() { [ $(ls $W/prob/$1/*.npy 2>/dev/null | wc -l) -ge 22 ]; }
cmp() {  # cmp LABEL BASE CAND: compare_dirs for both configurations and both label versions
  local c s
  for c in $CFGS; do for s in "" _closed; do
    [ -d $W/post/${2}_$c$s ] && [ -d $W/post/${3}_$c$s ] || continue
    log "COMPARE $1 ($c${s:+, hole-filled labels}): $($MPY -m nnunet_comparison.compare_dirs $W/post/${2}_$c$s $W/post/${3}_$c$s 2>&1 | tail -1)"
  done; done
}
done_a1=; done_a2=; done_b=; done_c=; done_d1=; done_d2=
log "armed"
while [ $(date +%s) -lt $END ]; do
  if [ -z "$done_a1" ] && have p22_colab_ft256bema; then $W/scratch/score4.sh p22_colab_ft256bema >> $O 2>&1; done_a1=1; fi
  if [ -z "$done_a2" ] && have p22_colab_ft192cema; then $W/scratch/score4.sh p22_colab_ft192cema >> $O 2>&1; done_a2=1; fi
  if [ -z "$done_b" ] && timeout 120 $W/vmssh $V "grep -q 'TRANSITION ft chosen single model' /root/vesuvius-work/logs/arms.txt" < /dev/null 2>/dev/null; then
    for n in ft192_ema; do
      for k in 1 2 3; do have vm_$n && break; $W/scratch/pull_vm_prob.sh $n vm_$n >> $O 2>&1 || { log "FAIL pull $n (try $k of 3)"; sleep 120; }; done
      have vm_$n && $W/scratch/score4.sh vm_$n >> $O 2>&1
    done
    done_b=1
  fi
  if [ -z "$done_c" ] && have vm_ft192_ema && have p22_colab_ft256bema; then
    for m in prob logit; do
      n=p22_f${m}_ft192ema_ft256bema
      have $n || $W/venv/bin/python -m nnunet_comparison.fuse_probs --mode $m --out $W/prob/$n $W/prob/vm_ft192_ema:0.5 \
        $W/prob/p22_colab_ft256bema:0.5 >> $O 2>&1
      $W/scratch/score4.sh $n >> $O 2>&1
    done
    done_c=1
  fi
  if [ -z "$done_d1" ] && [ -n "$done_b" ] && [ -n "$done_a2" ]; then
    cmp "A/B ft192c vs ft192 (EMA weights)" vm_ft192_ema p22_colab_ft192cema; done_d1=1; fi
  if [ -z "$done_d2" ] && [ -n "$done_c" ]; then
    cmp "single ft256b vs ft192 (EMA weights)" vm_ft192_ema p22_colab_ft256bema
    cmp "single ft192 EMA vs final128" vm_final128 vm_ft192_ema
    for m in prob logit; do
      cmp "fusion ($m) ft192+ft256b vs ft192 alone" vm_ft192_ema p22_f${m}_ft192ema_ft256bema
      cmp "fusion ($m) ft192+ft256b vs ft256b alone" p22_colab_ft256bema p22_f${m}_ft192ema_ft256bema
    done
    cmp "log-odds vs probability fusion (ft192+ft256b)" p22_fprob_ft192ema_ft256bema p22_flogit_ft192ema_ft256bema
    done_d2=1
  fi
  [ -n "$done_d1" ] && [ -n "$done_d2" ] && { log "all comparisons written"; exit 0; }
  sleep 300
done
log "stopped at the deadline (a1=$done_a1 a2=$done_a2 b=$done_b c=$done_c d1=$done_d1 d2=$done_d2)"
