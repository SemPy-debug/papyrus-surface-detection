#!/usr/bin/env bash
# pre_closed_labels.sh — job pre-step for a fine-tune on hole-filled training labels: copies closedseg701.tar (the
# <id>_seg.b2nd files after the 3x3x3 closing that participants proposed in Kaggle discussion 671160, made by
# tools/close_preprocessed_seg.py) from Drive, checks its MD5 and file count, and extracts it over the restored
# Dataset701 labels. Idempotent per session.
set -e
D=/content/nn/preprocessed/Dataset701_Papyrus/PapyrusPlans_3d_fullres; T=/content/snap/closedseg701.tar
R=${CLOSED_LABELS_REMOTE:-projects:vesuvius-project/data}   # rclone folder holding closedseg701.tar and its .md5
[ -d $D ] || { echo "no preprocessed folder $D"; exit 1; }
if [ -f $D/.closed_labels ]; then echo "closed labels already in place ($(cat $D/.closed_labels))"; exit 0; fi
rclone copy $R/closedseg701.tar /content/snap/ --retries 5
rclone copy $R/closedseg701.tar.md5 /content/snap/ --retries 5
(cd /content/snap && md5sum -c closedseg701.tar.md5)
n=$(tar -tf $T | grep -c '_seg\.b2nd$'); [ "$n" -ge 757 ] || { echo "only $n label files in the archive"; exit 1; }
tar -xf $T -C $D
echo "$n files, $(date +%H:%M:%S)" > $D/.closed_labels
echo "closed labels in place: $n files"
