import subprocess, sys
pk = ["nnunetv2==2.8.1", "dynamic-network-architectures==0.4.4", "batchgenerators==0.25.6", "batchgeneratorsv2==0.3.8",
      "acvl-utils==0.2.7", "connected-components-3d==4.1.1", "tifffile", "SimpleITK", "blosc2", "einops"]
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pk], capture_output=True, text=True)
print(r.returncode, r.stdout[-1500:], r.stderr[-2500:])
import torch, nnunetv2, blosc2, cc3d
from importlib.metadata import version
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "nnunetv2", version("nnunetv2"), "blosc2", blosc2.__version__)
