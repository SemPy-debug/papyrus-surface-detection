#!/usr/bin/env bash
# vm_get.sh REMOTE_FILE LOCAL_DIR — download a large file from the VM with Windows scp.exe straight to a Windows
# path (rsync through the WSL<->ssh.exe pipe fails on large files with EAGAIN), then compare SHA-256 on both ends.
set -euo pipefail
src=$1; dst=$2; V=root@<vm-host>; mkdir -p "$dst"; name=$(basename "$src")
/mnt/c/Windows/System32/OpenSSH/scp.exe -q -i <ssh-key> -o IdentitiesOnly=yes \
  -o BatchMode=yes -o ConnectTimeout=20 "$V:$src" "$(wslpath -w "$dst")\\$name"
r=$(timeout 300 $HOME/vesuvius-work/vmssh $V "sha256sum '$src'" < /dev/null | cut -d' ' -f1); l=$(sha256sum "$dst/$name" | cut -d' ' -f1)
[ "$r" = "$l" ] && echo "ok $dst/$name sha256 ${l:0:16}" || { echo "CHECKSUM MISMATCH $name: remote $r local $l"; exit 1; }
