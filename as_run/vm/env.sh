# source $HOME/vesuvius-work/env.sh — VM (root@<vm-host>) copy of the laptop env; <home>/vesuvius-work -> /root/vesuvius-work
export W=$HOME/vesuvius-work P=$HOME/vesuvius-work/code F=$HOME/vesuvius-work
export PYTHONPATH=$W/code XDG_CACHE_HOME=$W/cache TMPDIR=$W/tmp UV_CACHE_DIR=$W/cache/uv TORCH_HOME=$W/cache/torch TRITON_CACHE_DIR=$W/cache/triton TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor PYTHONDONTWRITEBYTECODE=1 TRITON_DEFAULT_FP_FUSION=1
export nnUNet_raw=$W/data/raw nnUNet_preprocessed=$W/data/preprocessed nnUNet_results=$W/results
export PATH=$W/venv/bin:$HOME/.local/bin:$PATH MPY=$W/metric/venv/bin/python
