"""mem_member.py MODEL_DIR CHECKPOINT CT_TIF CAP_GIB - GPU memory of one ensemble member in the Kaggle inference path
(nnunet_comparison/kaggle_sheet_inference.py load_models + fused_probability: nnUNetPredictor, step 0.5, Gaussian,
mirroring, everything on the device), with PyTorch's allocator capped at CAP_GIB (a 16 GB Kaggle GPU leaves about
14.5 GiB after the CUDA context). Prints peak allocated / reserved memory, seconds, and whether nnU-Net fell back to
CPU result arrays (its own retry after an out-of-memory error)."""
import contextlib
import io
import sys
import time

import numpy as np
import tifffile
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

model, ck, ct_path, cap = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
dev = torch.device("cuda")
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 2**30 / total), 0)
p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, perform_everything_on_device=True,
                    device=dev, verbose=False, verbose_preprocessing=False, allow_tqdm=False)
p.initialize_from_trained_model_folder(model, use_folds=("1",), checkpoint_name=ck)
ct = tifffile.imread(ct_path).astype(np.float32)
torch.cuda.reset_peak_memory_stats()
buf = io.StringIO()
t0 = time.time()
status = "ok"
try:
    with contextlib.redirect_stdout(buf):
        _, prob = p.predict_single_npy_array(ct[None], {"spacing": [1.0, 1.0, 1.0]}, None, None, True)
except torch.OutOfMemoryError as e:
    status = f"OOM: {str(e)[:120]}"
sec = time.time() - t0
fell_back = "unsuccessful" in buf.getvalue()
print(f"{p.configuration_manager.patch_size} {ck}: {status}; peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
      f"peak reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB (cap {cap} GiB), {sec:.1f} s, "
      f"CPU-array fallback: {fell_back}")
