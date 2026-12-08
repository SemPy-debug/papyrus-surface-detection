#!/usr/bin/env bash
# start_ft192c.sh — starts the overnight hole-filled-label A/B (job ft192c in session fc1) once the VM's 128^3 run has
# finished: waits for transition_vm.sh's "128^3 run finished" line in the VM's logs/arms.txt (written after it copied
# snapshots/final128.pth, from which it starts the VM's own ft192 at once), pulls that file with vm_get.sh (SHA-256
# compared on both ends), checks that it loads with trainer metadata and finite weights, copies it to Drive
# (models/init/final128.pth, MD5 compared), checks Drive's hole-filled labels (data/closedseg701.tar against its .md5),
# waits for a free Colab GPU slot while colab/gpu_slots.txt says 1 and another A100 session is listed, then starts
# colab_resume.sh ft192c fc1 start (detached; it sets up the session, runs the pre-step and supervises restarts).
# Gives up with an ALERT if final128 is not there by 23:59 or no slot frees up by 03:30 (results would come after noon). Events: logs/colab_events.log
# ("COLAB FT192C ..."); log: colab/start_ft192c.log.
source $HOME/vesuvius-work/env.sh
E=$W/logs/colab_events.log; X=$W/colab; L=$X/start_ft192c.log; V=root@<vm-host>; VW=/root/vesuvius-work
RF=$VW/snapshots/final128.pth; D=<project-drive>/runs/vm-final128; PY=$W/venv/bin/python; P=projects:vesuvius-project
ev() { echo "$(date -Is) COLAB FT192C $*" >> $E; echo "$(date +%T) $*" >> $L; }
exec 8> $X/start_ft192c.lock; flock -n 8 || { echo "start_ft192c.sh already runs" >&2; exit 1; }
ev "armed: waits for the VM's final128 (128^3 run ends about 17:15), then starts ft192c (hole-filled labels) on Colab"
end1=$(date -d 'today 23:59' +%s)
until timeout 120 $W/vmssh $V "grep -qF '128^3 run finished' $VW/logs/arms.txt && test -s $RF" < /dev/null > /dev/null 2>&1; do
  [ $(date +%s) -gt $end1 ] && { ev "ALERT the VM's final128 did not appear by 23:59: ft192c not started"; exit 1; }
  sleep 300
done
ev "the VM's 128^3 run finished; pulling snapshots/final128.pth"
mkdir -p $D; ok=0
for try in 1 2 3 4 5; do
  rm -f $D/final128.pth
  if timeout 3600 $W/vm/vm_get.sh $RF $D >> $L 2>&1; then ok=1; break; fi
  sleep 120
done
[ $ok -eq 1 ] || { ev "ALERT final128.pth could not be pulled from the VM (5 tries, see colab/start_ft192c.log)"; exit 1; }
info=$($PY - $D/final128.pth 2>>$L <<'PYEOF'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
assert ck.get("trainer_name") and ck.get("init_args") is not None, "missing trainer metadata"
n = 0
for k, v in ck["network_weights"].items():
    if torch.is_tensor(v) and v.is_floating_point():
        assert torch.isfinite(v).all(), f"non-finite weights in {k}"
        n += v.numel()
assert n > 1_000_000, f"only {n} weights"
print(f"epoch {ck.get('current_epoch')}, {ck['trainer_name']}, {n / 1e6:.1f}M weights")
PYEOF
) || { ev "ALERT final128.pth does not load with finite weights: ft192c not started"; exit 1; }
sha=$(sha256sum $D/final128.pth | cut -c1-16)
ev "final128.pth pulled ($info, sha256 $sha); copying it to Drive"
ok=0
for try in 1 2 3; do
  rclone copyto $D/final128.pth $P/models/init/final128.pth --retries 3 >> $L 2>&1
  [ "$(rclone md5sum $P/models/init/final128.pth 2>>$L | cut -d' ' -f1)" = "$(md5sum $D/final128.pth | cut -d' ' -f1)" ] && { ok=1; break; }
  sleep 60
done
[ $ok -eq 1 ] || { ev "ALERT final128.pth could not be copied to Drive with a matching MD5: ft192c not started"; exit 1; }
[ "$(rclone md5sum $P/data/closedseg701.tar 2>>$L | cut -d' ' -f1)" = "$(rclone cat $P/data/closedseg701.tar.md5 2>>$L | cut -d' ' -f1)" ] \
  || { ev "ALERT Drive's closedseg701.tar does not match its .md5: ft192c not started"; exit 1; }
end2=$(date -d 'tomorrow 03:30' +%s); waited=0
while [ "$(cat $X/gpu_slots.txt 2>/dev/null)" = 1 ]; do
  o=$(timeout 120 colab sessions 2>/dev/null) || { sleep 120; continue; }
  grep "Hardware: A100" <<<"$o" | grep -qv "^\[fc1" || break
  [ $waited -eq 0 ] && ev "waiting for the Colab GPU slot ($(grep 'Hardware: A100' <<<"$o" | cut -d' ' -f1 | tr '\n' ' ')is still running; one GPU session at a time)"
  waited=1
  [ $(date +%s) -gt $end2 ] && { ev "ALERT no Colab GPU slot became free by 03:30 (a later start would end after noon): ft192c not started"; exit 1; }
  sleep 300
done
( cd $X && export TRIES=16 && exec setsid nohup ./colab_resume.sh ft192c fc1 start > $X/colab_resume_ft192c.stdout 2>&1 < /dev/null ) 8>&- &
sleep 60
grep -q "start: ft192c" $E && ev "START ft192c handed to colab_resume.sh (session fc1; init final128 $sha)" \
  || ev "ALERT colab_resume.sh ft192c did not start (see colab/colab_resume_ft192c.stdout)"
