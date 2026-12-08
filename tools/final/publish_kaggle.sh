#!/usr/bin/env bash
# publish_kaggle.sh STAGE_DIR "message"
#   Upload a staged private dataset version, wait until Kaggle serves the NEW asset inventory (byte-identical
#   to the staged one), then push the private notebook. Pushing earlier makes the run attach the previous
#   dataset version, and the notebook's SHA-256 check then stops it ("Expected exactly one asset ZIP, found 0").
#   Publishes to Kaggle (private): run it deliberately. Submitting to the competition is a separate step.
#   KAGGLE_CLI (from .env, default kaggle) is the Kaggle command-line client; it reads its own API token.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
stage=$(readlink -f "$1"); msg=$2; kg=$KAGGLE_CLI
# The CLI keeps upload state under TMPDIR and refuses a folder other users can write (e.g. a Windows drive seen
# from WSL); use a private folder in the work directory.
export TMPDIR=$W/tmp/kaggle-cli; mkdir -p "$TMPDIR"; chmod 700 "$TMPDIR"
slug=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['id'])" "$stage/dataset/dataset-metadata.json")
want=$(python3 -c "import hashlib,sys,zipfile; print(hashlib.sha256(zipfile.ZipFile(sys.argv[1]).read('vesuvius-sheet-assets.json')).hexdigest())" \
  "$stage/dataset/vesuvius-sheet-assets.zip")
# a slug that does not exist yet is created (private); an existing one gets a new version
if timeout 120 "$kg" datasets status "$slug" > /dev/null 2>&1; then
  (cd "$stage" && timeout 1800 "$kg" datasets version -p dataset -m "$msg" 2>&1 | grep -v "%|" | tail -2)
else
  (cd "$stage" && timeout 1800 "$kg" datasets create --keep-tabular -p dataset 2>&1 | grep -v "%|" | tail -2)
fi
tmp=$(mktemp -d)
for i in $(seq 1 60); do
  rm -f "$tmp"/*
  timeout 120 "$kg" datasets download "$slug" -f vesuvius-sheet-assets.json -p "$tmp" >/dev/null 2>&1 || true
  f=$(ls "$tmp"/* 2>/dev/null | head -1 || true)
  if [ -n "$f" ]; then
    case "$f" in *.zip) python3 -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); open(sys.argv[2],'wb').write(z.read(z.namelist()[0]))" "$f" "$tmp/m.json"; f=$tmp/m.json;; esac
    got=$(sha256sum "$f" | cut -d' ' -f1)
    if [ "$got" = "$want" ]; then echo "new dataset version is live ($slug)"; break; fi
  fi
  [ "$i" -eq 60 ] && { echo "dataset version not live after 30 min; notebook NOT pushed"; exit 1; }
  sleep 30
done
rm -rf "$tmp"
(cd "$stage" && timeout 120 "$kg" kernels push -p kernel 2>&1 | tail -1)
