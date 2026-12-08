#!/usr/bin/env bash
# restore_data.sh extract|verify — VM side: brings this project's Colab inputs from Google Drive
# (Drive_Projects/vesuvius-project/data; the projects: remote that `colab-drive mount` installs) into the session
# without storing the tar parts: each part is streamed (rclone cat) into tar, its MD5 is computed on the way and
# compared with Drive's MD5, and the extracted (or listed) files are compared with data701.files.txt (name and size).
#   extract  Dataset701_Papyrus into /content/nn/preprocessed; v_*.tif, val_manifest.csv, snap/vm_ep500.pth into /content
#   verify   the same streams, listed instead of extracted (no disk use): proves the archive is complete and intact
# Run it in the foreground with colab-sh. It prints a heartbeat line every 20 s: colab exec drops the stream after 60 s
# without output, and a session with no connected client is reclaimed after ~20 min (fc1t2 and fc1t4 vanished that way
# in the silent 22-min restore on 4 Dec; the busy kernel alone does not keep it). Progress and the result (a
# DONE or FAIL line) go to stdout and /content/logs/restore.out; exit status 0 only if everything verified.
M=${1:?usage: restore_data.sh extract|verify}; P=projects:vesuvius-project/data; T=/content/restore; O=/content/logs/restore.out
mkdir -p $T /content/logs /content/nn/preprocessed; rm -f $T/*.md5.part $T/list.txt
say() { echo "$(date -u +%H:%M:%S) restore $*" | tee -a $O; }
fail() { say "FAIL $M: $*"; exit 1; }
say "start $M"
( while kill -0 $$ 2>/dev/null; do sleep 20; kill -0 $$ 2>/dev/null && echo "$(date -u +%H:%M:%S) restore working: $(df -BG --output=used /content 2>/dev/null | tail -1 | tr -d ' ') used on /content"; done ) &
HB=$!; trap 'kill $HB 2>/dev/null' EXIT   # heartbeat (stdout only, not restore.out); stops with the script
rclone md5sum $P > $T/drive.md5 && rclone copyto $P/data701.files.txt $T/data701.files.txt || fail "cannot read $P"
parts=$(awk '{print $2}' $T/drive.md5 | grep -E '^data701\.tar\.part-[0-9]+$' | LC_ALL=C sort)
n=$(echo "$parts" | wc -w); [ $n -gt 0 ] || fail "no tar parts in $P"
say "$n parts listed in Drive"
stream() {  # concatenated parts on stdout; each part's MD5 into $T/<part>.md5.part
  local p i=0
  for p in $parts; do
    rclone cat $P/$p | tee >(md5sum | cut -d' ' -f1 > $T/$p.md5.part) || { echo "stream of $p failed" >&2; return 1; }
    i=$((i + 1))
    if [ $((i % 5)) -eq 0 ] || [ $i -eq $n ]; then echo "$(date -u +%H:%M:%S) restore $i/$n parts streamed" | tee -a $O >&2; fi
  done
  return 0   # explicit: the loop's last test must not become the function's status
}
if [ $M = extract ]; then
  set -o pipefail
  stream | tar -xf - -C /content/nn/preprocessed || fail "tar extraction"
  (cd /content/nn/preprocessed/Dataset701_Papyrus && find . -type f -printf '%P %s\n') | LC_ALL=C sort > $T/list.txt
else
  set -o pipefail
  stream | tar -tvf - | awk '$1 ~ /^-/ {sub(/^Dataset701_Papyrus\//, "", $6); print $6, $3}' | LC_ALL=C sort > $T/list.txt || fail "tar listing"
fi
for i in $(seq 60); do [ -z "$(find $T -name '*.md5.part' -empty)" ] && break; sleep 1; done   # let the MD5 side streams finish
bad=0
for p in $parts; do
  a=$(cat $T/$p.md5.part 2>/dev/null); b=$(awk -v p=$p '$2 == p {print $1}' $T/drive.md5)
  [ -n "$a" ] && [ "$a" = "$b" ] || { say "MD5 mismatch $p (stream ${a:-none}, Drive $b)"; bad=1; }
done
d=$(LC_ALL=C sort $T/data701.files.txt | diff - $T/list.txt | grep -c '^[<>]')
[ "$d" -eq 0 ] || { say "file list differs from data701.files.txt in $d lines"; bad=1; }
v=$(awk '$2 == "val_snap.tar" {print $1}' $T/drive.md5)
if [ $M = extract ]; then
  rclone cat $P/val_snap.tar | tee >(md5sum | cut -d' ' -f1 > $T/val_snap.md5.part) | tar -xf - -C /content || { say "val_snap.tar extraction failed"; bad=1; }
else
  rclone cat $P/val_snap.tar | tee >(md5sum | cut -d' ' -f1 > $T/val_snap.md5.part) | tar -tf - > $T/val_list.txt || { say "val_snap.tar listing failed"; bad=1; }
fi
for i in $(seq 30); do [ -s $T/val_snap.md5.part ] && break; sleep 1; done
[ "$(cat $T/val_snap.md5.part 2>/dev/null)" = "$v" ] || { say "MD5 mismatch val_snap.tar"; bad=1; }
if [ $M = verify ]; then
  [ "$(grep -c '^v_.*\.tif$' $T/val_list.txt)" -eq 22 ] && grep -qx val_manifest.csv $T/val_list.txt && grep -qx snap/vm_ep500.pth $T/val_list.txt || { say "val_snap.tar content incomplete"; bad=1; }
else
  [ "$(ls /content/v_*.tif 2>/dev/null | wc -l)" -eq 22 ] && [ -s /content/val_manifest.csv ] && [ -s /content/snap/vm_ep500.pth ] || { say "validation files incomplete"; bad=1; }
fi
[ $bad -eq 0 ] || fail "see the lines above"
say "DONE $M: $n parts and val_snap.tar match Drive's MD5; $(wc -l < $T/list.txt) files match data701.files.txt"
