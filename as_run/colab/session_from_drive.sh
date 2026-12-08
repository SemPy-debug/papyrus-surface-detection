#!/usr/bin/env bash
# session_from_drive.sh SESSION [GPU|cpu] — sets up a new Colab session for this project from Google Drive (replaces
# push_data.sh, push_resume.sh, push_val.sh, drive_mount.sh and the colab-ssh parts of start_queue.sh and
# stage_branch.sh; shared tools only: colab, colab-sh, colab-drive): colab new (default A100, G4 if the A100 pool is empty) unless the session
# exists, the credit guard, colab-drive mount, restore_data.sh extract (Dataset701 and the validation volumes from
# Drive_Projects/vesuvius-project/data: streamed, MD5- and file-list-checked; its 20-s heartbeat keeps the kernel stream
# attached: Colab reclaims a session ~21 min after the last client traffic, busy kernel or not), the code over HTTP (colab upload), then packages (setup_env.py) and code (setup_code.py)
# through the kernel, checked from their output (colab exec always exits 0).
# Afterwards: upload the arm scripts to /content (colab upload), start the queue with
#   colab-sh -s S 'cd /content && chmod +x *.sh && (setsid nohup ./colab_queue.sh > /content/logs/queue.stdout 2>&1 < /dev/null &) && echo started'
# and the watcher with (setsid nohup colab/colab_watch.sh S &). Other initial weights: rclone copy them from WSL to
# projects:vesuvius-project/models/init, then colab-sh -s S 'rclone copy projects:vesuvius-project/models/init/<f> /content/snap'.
# Results back to Drive: drive_sync.sh (start/final) or drive_migrate.sh. Before stopping: colab-drive unmount -s S.
# While it runs it touches colab/busy_SESSION every minute (the credit guard counts that as work). Log:
# colab/session_from_drive_SESSION.log.
S=${1:?usage: session_from_drive.sh SESSION [GPU|cpu]}; G=${2:-A100}; W=$HOME/vesuvius-work; X=$W/colab; L=$X/session_from_drive_$S.log
log() { echo "$(date +%T) $*" | tee -a $L; }
die() { log "FAIL $*"; exit 1; }
if ! timeout 120 colab sessions 2>/dev/null | grep -q "^\[$S\]"; then
  log "creating session $S ($G)"
  if [ "$G" = cpu ]; then timeout 900 colab new -s $S >> $L 2>&1 || die "colab new"
  else
    n0=$(wc -l < $L)
    if ! timeout 900 colab new -s $S --gpu $G >> $L 2>&1; then
      # Empty A100 pool ("Service Unavailable", 4 Dec 12:29 and 12:48): fall back to a G4 (RTX PRO 6000, 96 GB; fits
      # 256^3 batch 1) unless G4_FALLBACK=0. Only when the A100 request failed for capacity and no session $S exists.
      if [ "$G" = A100 ] && [ "${G4_FALLBACK:-1}" = 1 ] && tail -n +$((n0 + 1)) $L | grep -q "Service Unavailable" \
         && ! timeout 120 colab sessions 2>/dev/null | grep -q "^\[$S\]"; then
        log "A100 pool empty: requesting a G4 for $S instead"
        timeout 900 colab new -s $S --gpu G4 >> $L 2>&1 || die "colab new (A100 and G4 both refused)"
        G=G4; log "session $S runs on a G4"
        echo "$(date -Is) COLAB SETUP $S runs on a G4 (A100 pool empty)" >> $W/logs/colab_events.log
      else die "colab new"; fi
    fi
  fi
fi
(while kill -0 $$ 2>/dev/null; do touch $X/busy_$S; sleep 60; done) &   # the guard counts setup as work (no GPU yet)
pgrep -f "colab_guard.sh $S\$" > /dev/null || (cd $X && setsid nohup ./colab_guard.sh $S > /dev/null 2>&1 < /dev/null &)
timeout 900 colab-drive mount -s $S >> $L 2>&1 || die "colab-drive mount"
for f in restore_data.sh drive_sync.sh xfer/code.tgz; do
  timeout 600 colab upload -s $S $X/$f /content/$(basename $f) >> $L 2>&1 || die "upload $f"
done
log "restoring the data from Drive (about 10-20 min)"
# -t 1800: no new restore line for 30 min means the session or the Drive stream is dead (lines come every ~5 min);
# timeout 5400 also bounds a stalled 'colab download' inside colab-sh (its HTTP request has no timeout)
timeout 5400 colab-sh -s $S -t 600 'bash /content/restore_data.sh extract' >> $L 2>&1 || die "restore (see /content/logs/restore.out on the VM)"
# run_checked TIMEOUT EXEC_TIMEOUT FILE PATTERN: colab exec FILE until its output matches PATTERN; up to 3 tries when
# the output shows a transient transport error ("Connection was lost" ended fb1t3's setup on 4 Dec 13:26 after the
# 20-min data restore). Both setup scripts are idempotent (pip install; tar extract + shim copy). Sets $out.
run_checked() {
  local t=$1 et=$2 f=$3 pat=$4 k
  for k in 1 2 3; do
    out=$(timeout $t colab exec -s $S --timeout $et -f $f 2>&1); echo "$out" >> $L
    grep -qE "$pat" <<<"$out" && return 0
    grep -qiE "connection was lost|lost connection|ended early|timed out|unavailable|bad gateway|reset by peer" <<<"$out" || return 1
    log "$(basename $f): transient error on try $k of 3; retrying in 30 s"; sleep 30
  done
  return 1
}
log "installing packages"
run_checked 1800 1200 $X/setup_env.py "^torch .* cuda (True|False)" || die "setup_env.py (no torch line)"
[ "$G" = cpu ] || grep -qE "^torch .* cuda True" <<<"$out" || die "setup_env.py (CUDA not available)"
# the success line prints the class names comma-space separated; a Python 3.13 traceback echoes the -c source, which
# also names them but without spaces, so the old pattern "nnUNetTrainerSheetSSL" passed on a failure
run_checked 900 600 $X/setup_code.py "'nnUNetTrainerSheetSSL', 'nnUNetTrainerSheetGap'" || die "setup_code.py (trainer classes not found)"
log "READY: data restored and verified, packages and code installed (next: arm scripts, queue, watcher; see the header)"
