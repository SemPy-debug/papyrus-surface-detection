#!/usr/bin/env bash
# Rebuild the official Kaggle v15 scorer on x86_64 Linux, including Ubuntu WSL.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
# METRIC_DIR (from .env via tools/env.sh, default $root/work/metric) is where scrollsurf/evaluate.py looks as well.
source "$root/tools/env.sh"
metric="$METRIC_DIR"
cache="$root/.cache/metric"
export TMPDIR="$metric/tmp" UV_CACHE_DIR="$cache/uv"
export UV_PYTHON_INSTALL_DIR="$cache/python" UV_LINK_MODE=hardlink
export XDG_CACHE_HOME="$cache" XDG_DATA_HOME="$cache" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$UV_CACHE_DIR" "$metric/vendor"
exec 9>"$metric/setup.lock"
flock 9
command -v uv >/dev/null || { echo 'Setup requires uv on PATH.' >&2; exit 1; }
command -v c++ >/dev/null || { echo 'Setup requires a C++17 compiler and make.' >&2; exit 1; }
python3 tools/setup_metric_resources.py "$metric/vendor"
uv python install 3.11.14 --no-bin
py="$(uv python find --managed-python 3.11.14)"
if [[ ! -x "$metric/venv/bin/python" ]]; then
    uv venv --python "$py" "$metric/venv"
fi
scanner="$metric/vendor/topological-metrics-kaggle"
envpy="$metric/venv/bin/python"
export PATH="$metric/venv/bin:$PATH"
uv pip install --python "$envpy" --no-index --find-links "$metric/vendor/wheels" -r "$scanner/requirements.txt"
pybind_dir="$("$envpy" -m pybind11 --cmakedir)"
src="$scanner/external/Betti-Matching-3D"
if ! PYTHONPATH="$scanner/src" "$envpy" -c 'from topometrics._bm_loader import load_betti_matching; load_betti_matching()' >/dev/null 2>&1; then
    cmake -S "$src" -B "$src/build" -DPYBIND11_FINDPYTHON=ON -Dpybind11_DIR="$pybind_dir" -DPython_EXECUTABLE="$envpy" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$src/build" --target betti_matching --parallel 2
fi
site_dir="$("$envpy" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
printf '%s\n' "$scanner/src" > "$site_dir/scrollsurf_metric_v15.pth"
"$envpy" -c 'from topometrics._bm_loader import load_betti_matching; load_betti_matching(); print("Official Vesuvius metric v15 ready")'
