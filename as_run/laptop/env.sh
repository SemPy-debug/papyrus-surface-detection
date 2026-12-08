# source ~/vesuvius-work/env.sh
export W=$HOME/vesuvius-work P=$HOME/vesuvius-work/code F=<project-drive>
export PYTHONPATH=$W/code XDG_CACHE_HOME=$W/cache TMPDIR=$W/tmp UV_CACHE_DIR=$W/cache/uv TORCH_HOME=$W/cache/torch TRITON_CACHE_DIR=$W/cache/triton TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor PYTHONDONTWRITEBYTECODE=1
export nnUNet_raw=$W/data/raw nnUNet_preprocessed=$W/data/preprocessed nnUNet_results=$W/results
export PATH=$W/venv/bin:$PATH
