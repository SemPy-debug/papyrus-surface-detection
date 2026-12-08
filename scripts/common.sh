# scripts/common.sh — sourced by scripts/check_env.sh and scripts/test_model.sh (bash).
# Reads the repository settings (tools/env.sh: <repo>/.env, a copy of env.example, plus defaults) and adds the
# test kit's own settings; each can be set in .env or in the environment:
#   CLOSED_MANIFEST  shipped hole-filled validation labels to compare with (default $WORK_DIR/data/val_closed/manifest.csv;
#                    test_model.sh always remakes them from the original labels with tools/make_closed_labels.py)
#   WEIGHTS_DIR      model folders and weights/SHA256SUMS (default <repo>/weights)
#   TEST_CHOICE      inference choice used when --choice is not given (see default_choice)
#   TEST_THREADS     CPU threads of the inference process (default 4)
source "$(dirname "${BASH_SOURCE[0]}")/../tools/env.sh"
: "${CLOSED_MANIFEST:=$WORK_DIR/data/val_closed/manifest.csv}"
: "${WEIGHTS_DIR:=$REPO/weights}"
export CLOSED_MANIFEST WEIGHTS_DIR
if [ -x "$TRAIN_VENV/bin/python" ]; then
  PY=$TRAIN_VENV/bin/python
else
  PY=$(command -v python3 || command -v python || echo python3)
fi

# The inference choice test_model.sh uses without --choice: the first that exists of $TEST_CHOICE, the shipped
# configs/final_choice.json, the choice train/transition_ft.sh wrote in this work folder, and the package-1 archive
# in the weights folder.
default_choice() {
  local c
  for c in "${TEST_CHOICE:-}" "$REPO/configs/final_choice.json" "$WORK_DIR/logs/compare192/final_choice.json" \
           "$WEIGHTS_DIR/kaggle/package1/vesuvius-sheet-assets.zip"; do
    if [ -n "$c" ] && [ -e "$c" ]; then echo "$c"; return 0; fi
  done
  return 1
}
