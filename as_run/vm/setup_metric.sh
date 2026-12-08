#!/usr/bin/env bash
# setup_metric.sh — official v15 scorer env on the VM from the pinned wheels + the compiled Betti-matching extension.
set -euo pipefail
export PATH=$HOME/.local/bin:$PATH UV_CACHE_DIR=$HOME/vesuvius-work/cache/uv UV_PYTHON_INSTALL_DIR=$HOME/vesuvius-work/cache/python
cd $HOME/vesuvius-work/metric
uv venv venv --python 3.11
uv pip install --python venv/bin/python --no-index --find-links vendor/wheels $(ls vendor/wheels | sed -E 's/-[0-9][^-]*-(py3|cp311).*//' | sort -u)
echo "$HOME/vesuvius-work/metric/vendor/topological-metrics-kaggle/src" > venv/lib/python3.11/site-packages/scrollsurf_metric_v15.pth
PYTHONPATH=$HOME/vesuvius-work/code venv/bin/python -c "from topometrics._bm_loader import load_betti_matching as l; m=l(); print('betti_matching OK', m.__file__)"
echo "METRIC READY"
