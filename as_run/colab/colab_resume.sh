#!/usr/bin/env bash
# colab_resume.sh JOB SESSION start|attach|resume — runs one Colab training job and restarts it automatically when its
# session ends before the job has finished (Colab ends a session after at most 24 h, or earlier on a disconnect or
# preemption).
#   start   set up SESSION from Drive (session_from_drive.sh: data, packages, code, credit guard), stage the job's initial
#           weights (and an earlier results folder of the same job, if Drive holds one), start the job (xfer/job_queue.sh:
#           optional pre-step, then xfer/colab_branch.sh) and its laptop tools (colab_watch.sh, drive_migrate.sh,
#           pull_ckpt.sh), then supervise it. A failed setup is retried every 15 min under new names (TRIES attempts).
#   attach  supervise a job that SESSION already runs (arm1's branch, started by its own queue).
#   resume  continue after the supervisor was stopped (e.g. a laptop restart): session and restarts used come from
#           colab/colab_resume_<JOB>.state; a session that is gone by then is restarted from Drive.
# Supervision, every 5 min. The job has finished once its last line is written ("<TAG>ema DONE", or a FAIL that a restart
# cannot fix; a training FAIL is resumable), in a watcher copy of its arm logs or in its Drive copy (out/logs). If the
# session is absent from three successful `colab sessions` listings in a row while the job is unfinished, a new session
# <SESSION>r1 (then r2; at most 2 restarts, counted only once a job really starts; a failed setup is retried every 15 min
# as <SESSION>r<n>t<k>, TRIES attempts) is set up from Drive, the job's results folder is copied back from Drive
# (models/colab-arms/results-arm_<TAG>, kept current by drive_sync.sh every 30 min, weights average included) and the
# job continues from that checkpoint (colab_branch.sh passes --c; REQUIRE_CKPT: a restart never starts over from the
# initial weights). No restart: while the session is listed or the listing fails, when Drive holds no checkpoint of the
# job, or when the session's watcher stopped it on purpose (except after a resumable training FAIL). The age of the job's
# newest Drive checkpoint is checked every 30 min (ALERT above 50 min). One supervisor per job (lock; the tools it starts
# do not inherit the lock). To end supervision without any restart: touch colab/colab_resume_<JOB>.stop.
# Events: logs/colab_events.log ("COLAB RESUME <JOB>: ..."); log: colab/colab_resume_<JOB>.log.
# JOB file colab/jobs/<JOB>.env: TAG TRAINER CFG LR WARMUP EPOCHS EMA SAVE_EVERY DA INIT (file under /content/snap)
# INIT_DRIVE (the same file under the Drive project) HOURS (training hours: drive_migrate.sh deadline = now + HOURS + 3 h);
# optional PRE (a pre-step command run on the VM before training) and UPLOAD (more files of the xfer folder for /content).
# Known limits: every session's final Drive copy writes its logs to the same out/logs; an unnamed runtime ([?]) in the
# listing blocks restarts (ALERT after 3 checks); a session that dies within minutes after the job's last line, before
# the watcher fetched it, is restarted (the job then re-predicts from its last Drive checkpoint).
# Knobs: TRIES (6: setup attempts per start or restart). Test knobs: RESUME_SLEEP (300 s), RETRY_SLEEP (900 s), SFD (session setup script), XFER (folder with colab_branch.sh,
# job_queue.sh), DRIVE_PROJECT, EVENTS_LOG, SYNC_EVERY (seconds between the job's Drive copies), NO_SCORE (passed to the
# watcher), STOP_WAIT and LAPTOP (passed to drive_migrate.sh), NO_PULL (no pull_ckpt.sh).
source $HOME/vesuvius-work/env.sh
J=${1:?usage: colab_resume.sh JOB SESSION start|attach|resume}; S0=${2:?usage: colab_resume.sh JOB SESSION start|attach|resume}; MODE=$3
X=$W/colab; JF=$X/jobs/$J.env; L=$X/colab_resume_$J.log; STATE=$X/colab_resume_$J.state; STOPF=$X/colab_resume_$J.stop
export EVENTS_LOG=${EVENTS_LOG:-$W/logs/colab_events.log}; E=$EVENTS_LOG
P=${DRIVE_PROJECT:-projects:vesuvius-project}; XF=${XFER:-$X/xfer}; SFD=${SFD:-$X/session_from_drive.sh}
ev() { echo "$(date -Is) COLAB RESUME $J: $*" >> $E; echo "$(date +%T) $*" >> $L; }
case "$MODE" in start|attach|resume) ;; *) echo "usage: colab_resume.sh JOB SESSION start|attach|resume" >&2; exit 2 ;; esac
[ -f "$JF" ] || { echo "no job file $JF" >&2; exit 2; }
. "$JF"
for v in TAG TRAINER CFG LR WARMUP EPOCHS EMA SAVE_EVERY DA INIT INIT_DRIVE HOURS; do
  [ -n "${!v}" ] || { echo "job file $JF lacks $v" >&2; exit 2; }; done
[ "$(basename "$INIT")" = "$(basename "$INIT_DRIVE")" ] && [ "${INIT%/*}" = /content/snap ] || {
  echo "INIT must be /content/snap/<the file name of INIT_DRIVE>" >&2; exit 2; }
[[ $S0 =~ ^[a-z0-9]+$ ]] || { echo "session name: lowercase letters and digits only" >&2; exit 2; }
for u in $UPLOAD; do [ -f "$XF/$u" ] || { echo "UPLOAD file $XF/$u is missing" >&2; exit 2; }; done
exec 7> $X/colab_resume_$J.lock; flock -n 7 || { echo "colab_resume.sh $J already runs" >&2; exit 1; }
tp=""; T_LAUNCH=0; NEWS=""
trap '[ -n "$tp" ] && kill $tp 2>/dev/null; ev "ALERT supervisor stopped by a signal (job $TAG is no longer restarted automatically; colab_resume.sh $J $S0 resume continues)"; exit 1' HUP INT TERM
FD=Dataset701_Papyrus/${TRAINER}__SheetPlans__${CFG}/fold_1; RA=$P/models/colab-arms/results-arm_$TAG
FINAL_EMA="^[0-9:]+ ${TAG}ema (DONE|FAIL (predict|no checkpoint_final_ema|no checkpoint to resume))"
FINAL_MAIN="^[0-9:]+ $TAG FAIL (wrong split|no initial checkpoint|pre-step)"

listed() {  # listed SESSION: 0 listed, 1 absent from a successful listing, 2 unknown (listing failed, or a "[?]" entry)
  local o; o=$(timeout 120 colab sessions 7>&- 2>/dev/null) || return 2
  grep -q "^\[$1\]" <<<"$o" && return 0
  grep -q '^\[?\]' <<<"$o" && return 2
  return 1
}
absent() {  # absent SESSION: 0 definitely absent, 1 listed, 2 still unknown after 3 tries
  local i st
  for i in 1 2 3; do listed $1; st=$?; [ $st -eq 1 ] && return 0; [ $st -eq 0 ] && return 1; sleep 30; done
  return 2
}
job_dirs() { local d; for d in $X/watch_$S0 $X/watch_${S0}r* $X/watch_${S0}t*; do [ -d "$d" ] && echo "$d"; done; }
finished() {  # the job's last line is in a watcher copy of its arm logs (any session of this job)
  local d
  for d in $(job_dirs); do
    grep -qE "$FINAL_EMA" $d/arm_${TAG}ema.out 2>/dev/null && return 0
    grep -qE "$FINAL_MAIN" $d/arm_$TAG.out 2>/dev/null && return 0
  done
  return 1
}
finished_drive() {  # second source before a restart: the arm logs in the job's Drive copy
  rclone cat "$P/out/logs/arm_${TAG}ema.out" 7>&- 2>/dev/null | grep -qE "$FINAL_EMA" && return 0
  rclone cat "$P/out/logs/arm_$TAG.out" 7>&- 2>/dev/null | grep -qE "$FINAL_MAIN"
}
resumable_fail() { tail -3 $X/watch_$1/arm_$TAG.out 2>/dev/null | grep -qE "^[0-9:]+ $TAG FAIL training"; }
watcher_stop() {  # watcher_stop SESSION: prints the reason when the session's watcher stopped it on purpose
  local l; l=$(grep -E "COLAB session $1 stopped \(" $E 2>/dev/null | tail -1)
  [ -n "$l" ] || return 1
  sed -E 's/.* stopped \((.*)\)$/\1/' <<<"$l"
}
drive_ckpt_age() {  # minutes since the job's newest resumable checkpoint in Drive was written (empty: none)
  local j; j=$(rclone lsjson --files-only "$RA/$FD/" 7>&- 2>/dev/null) || { echo ""; return 0; }
  python3 -c "
import json, sys, datetime as d
f = [x for x in json.loads(sys.argv[1] or '[]') if x['Name'] in ('checkpoint_final.pth', 'checkpoint_latest.pth', 'checkpoint_best.pth')]
t = [d.datetime.strptime(x['ModTime'][:19], '%Y-%m-%dT%H:%M:%S').replace(tzinfo=d.timezone.utc) for x in f]
print(int((d.datetime.now(d.timezone.utc) - max(t)).total_seconds() // 60) if t else '')" "$j" 2>/dev/null
}
save_state() { printf 'S0=%s\nSESSION=%s\nRESTARTS=%s\n' "$S0" "$1" "$2" > $STATE; }
stop_verified() {  # stop_verified SESSION: unmount Drive, stop, confirm the session is no longer listed
  local s=$1 i o
  timeout 900 colab-drive unmount -s $s > /dev/null 2>&1 7>&-
  for i in 1 2 3 4 5 6; do
    timeout 120 colab stop -s $s > /dev/null 2>&1 7>&-; sleep 20
    o=$(timeout 120 colab sessions 7>&- 2>/dev/null) && ! grep -qE "^\[($s|\?)\]" <<<"$o" && return 0
    sleep 30
  done
  ev "ALERT could not confirm that $s stopped (check colab sessions; it uses credits)"; return 1
}
setup() {  # setup SESSION: a new session with the data, packages, code and credit guard, all from Drive
  local s=$1 rc
  ev "setting up $s from Drive (about 30 min: data restore, packages, code)"
  $SFD $s >> $L 2>&1 7>&-; rc=$?
  [ $rc -eq 0 ] && ev "$s ready (data restored from Drive and verified)" || ev "setup of $s failed (rc $rc)"
  return $rc
}
launch() {  # launch SESSION RESTART: stage from Drive, upload the job, start it, arm the watcher, Drive copy and pull
  local s=$1 n=$2 o dl f i ok
  ( while kill -0 $$ 2>/dev/null; do touch $X/busy_$s; sleep 60; done ) 7>&- & tp=$!   # the credit guard counts staging as work
  o=$(colab-sh -s $s -t 1800 7>&- 2>&1 <<STAGE
set -e; mkdir -p /content/snap /content/logs
rclone copy '$P/$INIT_DRIVE' /content/snap/ --retries 5
if [ -n "\$(rclone lsf '$RA' 2>/dev/null)" ]; then
  rclone copy '$RA' '/content/results-arm_$TAG' --retries 5 --transfers 4
  echo "restored results-arm_$TAG: \$(ls /content/results-arm_$TAG/Dataset701_Papyrus/*/fold_1/ 2>/dev/null | tr '\n' ' ')"
fi
[ -s '$INIT' ]
echo staged
STAGE
); echo "$o" >> $L
  if ! grep -q '^staged' <<<"$o"; then ev "staging on $s failed (initial weights or results folder not copied from Drive)"; kill $tp; tp=""; return 1; fi
  if [ $n -ge 1 ] && ! grep -qE '^restored results-arm_.*checkpoint_(final|latest|best)\.pth' <<<"$o"; then
    ev "no checkpoint of $TAG in Drive to resume from (a restart never starts over)"; kill $tp; tp=""; return 1; fi
  grep -q '^restored' <<<"$o" && ev "$(grep -m1 '^restored' <<<"$o" | cut -c1-300)"
  { grep -E '^[A-Z_]+=' "$JF"; [ $n -ge 1 ] && echo "RESUME=$n" && echo "REQUIRE_CKPT=1"; [ -n "$SYNC_EVERY" ] && echo "SYNC_EVERY=$SYNC_EVERY"; } > $X/job_$s.env
  for f in "$XF/colab_branch.sh|/content/colab_branch.sh" "$XF/job_queue.sh|/content/job_queue.sh" "$X/job_$s.env|/content/job.env" \
           $(for u in $UPLOAD; do echo "$XF/$u|/content/$u"; done); do
    timeout 600 colab upload -s $s "${f%%|*}" "${f##*|}" >> $L 2>&1 7>&- || { ev "upload to $s failed: ${f%%|*}"; kill $tp; tp=""; return 1; }
  done
  o=$(colab-sh -s $s -t 300 7>&- 'cd /content && chmod +x *.sh && (setsid nohup ./job_queue.sh > /content/logs/queue.stdout 2>&1 < /dev/null &) && sleep 30 && cat /content/logs/queue.out /content/logs/arm_*.out 2>/dev/null' 2>&1); echo "$o" >> $L
  if ! grep -q "queue start (job $TAG" <<<"$o" || grep -q "queue refused" <<<"$o"; then ev "the job did not start on $s"; kill $tp; tp=""; return 1; fi
  echo "$TAG ${TAG}ema" > $X/extra_arms_$s.txt
  mkdir -p $X/watch_$s
  dl=$(date -d "+$(( HOURS + 3 )) hours" '+%Y-%m-%d %H:%M')
  ok=0
  for i in 1 2; do
    # the check runs in the foreground and only the tool itself goes to the background (a backgrounded "a || (b)" list
    # forks a subshell that waits for the tool for hours and would keep the supervisor's lock, fd 7, open)
    if ! pgrep -f "colab_watch.sh $s\$" > /dev/null; then
      ( cd $X && exec setsid nohup ./colab_watch.sh $s > /dev/null 2>&1 < /dev/null ) 7>&- & fi
    if ! pgrep -f "drive_migrate.sh $s " > /dev/null; then
      ( cd $X && export DRIVE_PROJECT=$P && exec setsid nohup ./drive_migrate.sh $s "$dl" > $X/drive_migrate_$s.out 2>&1 < /dev/null ) 7>&- & fi
    if [ -z "$NO_PULL" ] && ! pgrep -f "pull_ckpt.sh $s " > /dev/null; then
      ( cd $X && exec setsid nohup ./pull_ckpt.sh $s $TAG $TRAINER $CFG > /dev/null 2>&1 < /dev/null ) 7>&- & fi
    sleep 15
    pgrep -f "colab_watch.sh $s\$" > /dev/null && pgrep -f "drive_migrate.sh $s " > /dev/null && { ok=1; break; }
  done
  kill $tp; tp=""; T_LAUNCH=$(date +%s)
  [ $ok -eq 1 ] || ev "ALERT on $s the watcher or drive_migrate did not start (see colab/drive_migrate_$s.out): the job runs without them"
  ev "$TAG started on $s$( [ $n -ge 1 ] && echo " (restart $n, from the Drive checkpoint)"): watcher, credit guard and Drive copy armed (final copy by $dl at the latest)"
}
try_sessions() {  # try_sessions BASE RESTART: set up and launch, retried under new names every RETRY_SLEEP; sets NEWS
  local base=$1 n=$2 k s
  for k in $(seq ${TRIES:-6}); do
    s=$base; [ $k -gt 1 ] && s=${base}t$k
    if [ -e $X/watch_$s ]; then ev "the watch folder of $s exists: skipping that name"; continue; fi
    absent $s; case $? in
      1) ev "$s already exists: skipping that name"; continue ;;
      2) ev "the session listing fails: cannot check $s; next try in $(( ${RETRY_SLEEP:-900} / 60 )) min"; sleep ${RETRY_SLEEP:-900}; continue ;;
    esac
    if setup $s && launch $s $n; then NEWS=$s; return 0; fi
    ev "attempt $k of ${TRIES:-6} on $s failed: stopping $s$( [ $k -lt ${TRIES:-6} ] && echo "; next attempt in $(( ${RETRY_SLEEP:-900} / 60 )) min")"
    stop_verified $s
    [ $k -lt ${TRIES:-6} ] && sleep ${RETRY_SLEEP:-900}
  done
  return 1
}
supervise() {  # supervise SESSION RESTARTS_USED
  local cur=$1 n=$2 miss=0 unk=0 st why age lastck=0
  save_state $cur $n
  ev "supervising $TAG on $cur (restarts used: $n of 2; checks every $(( ${RESUME_SLEEP:-300} / 60 )) min)"
  while :; do
    sleep ${RESUME_SLEEP:-300}
    [ -f $STOPF ] && { ev "stop file found: supervision ends, no restart"; return 0; }
    finished && { ev "$TAG finished (its last line is written): supervision ends"; return 0; }
    listed $cur; st=$?
    if [ $st -eq 0 ]; then
      miss=0; unk=0
      if [ $(( $(date +%s) - lastck )) -ge 1800 ] && [ $(( $(date +%s) - T_LAUNCH )) -ge 3000 ]; then
        lastck=$(date +%s); age=$(drive_ckpt_age)
        if [ -z "$age" ]; then ev "ALERT Drive holds no checkpoint of $TAG yet (a restart would be refused)"
        elif [ "$age" -gt 50 ]; then ev "ALERT the newest checkpoint of $TAG in Drive is $age min old (drive_sync copies every 30 min)"; fi
      fi
      continue
    fi
    if [ $st -eq 2 ]; then
      unk=$((unk + 1)); [ $((unk % 12)) -eq 3 ] && ev "ALERT the session listing has failed or shown an unnamed runtime for $unk checks: $cur cannot be checked, so no restart"
      continue
    fi
    miss=$((miss + 1)); [ $miss -ge 3 ] || continue
    finished && { ev "$TAG finished: supervision ends"; return 0; }
    finished_drive && { ev "$TAG finished (its last line is in its Drive copy): supervision ends"; return 0; }
    if why=$(watcher_stop $cur) && ! { [[ $why == "queue done"* ]] && resumable_fail $cur; }; then
      ev "ALERT $cur was stopped by its watcher ($why) before $TAG finished: no automatic restart (colab_resume.sh $J $S0 resume would restart it)"; return 1; fi
    if [ $n -ge 2 ]; then ev "ALERT $cur is gone before $TAG finished and both restarts are used: no further restart"; return 1; fi
    if [ -z "$(drive_ckpt_age)" ]; then ev "ALERT $cur is gone before $TAG finished, but Drive holds no checkpoint of it: no restart"; return 1; fi
    n=$((n + 1))
    ev "ALERT $cur is gone before $TAG finished: restart $n of 2 in a new session ${S0}r$n from the last checkpoint in Drive"
    if try_sessions ${S0}r$n $n; then cur=$NEWS; miss=0; unk=0; lastck=0; save_state $cur $n
    else ev "ALERT restart $n of $TAG failed in all ${TRIES:-6} attempts: no further restart"; return 1; fi
  done
}

if [ "$MODE" = start ]; then
  for d in $X/watch_$S0 $X/watch_${S0}r* $X/watch_${S0}t*; do [ -e "$d" ] && { echo "$d exists: use a new session name" >&2; exit 2; }; done
  absent $S0; [ $? -eq 0 ] || { echo "$S0 is listed, or the listing failed: start needs a new, unlisted session name" >&2; exit 2; }
  [ -n "$(rclone lsf "$P/$INIT_DRIVE" 7>&- 2>/dev/null)" ] || { echo "Drive has no $P/$INIT_DRIVE" >&2; exit 2; }
  ev "start: $TAG ($TRAINER $CFG, $EPOCHS epochs, LR $LR, EMA $EMA${PRE:+, pre-step}) in a new session $S0"
  try_sessions $S0 0 || { ev "ALERT start of $TAG failed in all ${TRIES:-6} attempts"; exit 1; }
  supervise $NEWS 0
elif [ "$MODE" = attach ]; then
  for d in $X/watch_${S0}r* $X/watch_${S0}t*; do [ -e "$d" ] && { echo "$d exists: use resume" >&2; exit 2; }; done
  absent $S0; [ $? -eq 0 ] && { echo "$S0 is not listed: attach needs a running session (resume restarts a gone one)" >&2; exit 2; }
  age=$(drive_ckpt_age); ev "attach: newest checkpoint of $TAG in Drive: ${age:-none}${age:+ min old}"
  pgrep -f "colab_watch.sh $S0\$" > /dev/null || ev "ALERT no watcher runs for $S0: its last lines cannot be seen"
  supervise $S0 0
else
  [ -f $STATE ] || { echo "no state file $STATE" >&2; exit 2; }
  [ "$S0" = "$(sed -n 's/^S0=//p' $STATE)" ] || { echo "state file $STATE is for another base name" >&2; exit 2; }
  SESSION=$(sed -n 's/^SESSION=//p' $STATE); RESTARTS=$(sed -n 's/^RESTARTS=//p' $STATE)
  ev "resume: supervising $TAG again on $SESSION (restarts used: $RESTARTS)"
  supervise $SESSION $RESTARTS
fi
