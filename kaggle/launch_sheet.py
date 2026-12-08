"""Offline bootstrap for the self-trained sheet model: install wheels, run one shard per GPU, archive.

    python launch_sheet.py --assets DIR --manifest .../test.csv --out /kaggle/working [--minutes 535]

The assets folder holds recipe.json, weights/, code/ and wheelhouse/ (verified by the notebook
before this script runs). Packages missing from the image are installed into a venv that sees the
image's site-packages; with a different Python the pure-Python wheels are installed without
dependency resolution as a fallback. Every subprocess gets the remaining time budget.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

PURE = ("nnunetv2", "dynamic_network_architectures", "acvl_utils", "batchgenerators", "batchgeneratorsv2", "yacs", "timm")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--minutes", type=float, default=535)
    ap.add_argument("--no-install", action="store_true", help="local replay: use the current interpreter as is")
    ap.add_argument("--install-only", action="store_true", help="install and import-check, then stop (image probe)")
    args = ap.parse_args()
    if not 0 < args.minutes <= 540:
        raise ValueError("Runtime budget must be positive and at most nine hours")
    deadline = time.time() + 60 * args.minutes
    assets, out = args.assets.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "tmp").mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(assets / "code"), PYTHONDONTWRITEBYTECODE="1", PIP_NO_INDEX="1",
               PIP_DISABLE_PIP_VERSION_CHECK="1", HF_HUB_OFFLINE="1", XDG_CACHE_HOME=str(out / "cache"),
               TORCH_HOME=str(out / "cache/torch"), MPLCONFIGDIR=str(out / "cache/matplotlib"),
               TMPDIR=str(out / "tmp"), nnUNet_raw=str(out / "tmp"), nnUNet_preprocessed=str(out / "tmp"),
               nnUNet_results=str(out / "tmp"))

    def invoke(command, **kw):
        left = deadline - time.time()
        if left <= 0:
            raise TimeoutError("Kaggle execution budget exhausted")
        return subprocess.run(list(map(str, command)), check=True, timeout=left, env=env, cwd=out, **kw)

    python = Path(sys.executable)
    if not args.no_install:
        wheels = assets / "wheelhouse"
        meta = json.loads((wheels / "nnunet-wheelhouse.json").read_text(encoding="utf-8"))
        venv = out / "offline-venv"
        # Kaggle's image has no ensurepip (Debian splits it out), so `venv` with pip fails there. A venv without
        # pip still sees the image's pip through the system site-packages, and that pip installs into the venv.
        invoke([python, "-m", "venv", "--system-site-packages", "--without-pip", venv])
        vpy = venv / "bin/python"
        try:
            invoke([vpy, "-m", "pip", "--version"])
            pip = [vpy, "-m", "pip"]
        except subprocess.CalledProcessError:
            pip = [python, "-m", "pip", "--python", vpy]
        python = vpy
        base = pip + ["install", "--no-index", "--no-cache-dir", "--find-links", wheels]
        matching = (meta["python"] == list(sys.version_info[:2]) and platform.system() == "Linux"
                    and platform.machine() == meta["machine"])
        try:
            if not matching:
                raise RuntimeError("image differs from the wheelhouse target")
            invoke(base + ["--only-binary=:all:", "-c", wheels / "constraints.txt",
                           "nnunetv2==2.8.1", "connected-components-3d==4.1.1"])
        except (RuntimeError, subprocess.CalledProcessError) as error:
            print(f"Pinned install unavailable ({error}); installing pure-Python wheels without resolution",
                  flush=True)
            names = [w for w in wheels.glob("*.whl") if w.name.split("-")[0] in PURE]
            invoke(base + ["--no-deps"] + names)
            try:
                invoke(base + ["--only-binary=:all:", "connected-components-3d"])
            except subprocess.CalledProcessError:
                print("cc3d wheel incompatible; the image's own cc3d (if any) is used", flush=True)
    probe = invoke([python, "-c", "import torch, nnunetv2; print(torch.cuda.device_count())"],
                   capture_output=True, text=True)
    gpus = int(probe.stdout.strip().splitlines()[-1])
    if args.install_only:
        versions = invoke([python, "-c", "import torch, nnunetv2, cc3d, importlib.metadata as m; "
                           "print(torch.__version__, m.version('nnunetv2'), m.version('connected-components-3d'))"],
                          capture_output=True, text=True).stdout.strip()
        print(json.dumps({"install": "ok", "python": str(python), "gpus": gpus, "versions": versions}), flush=True)
        return
    shards = max(1, gpus)
    masks = out / "masks"
    print(f"{gpus} GPU(s); {shards} shard(s); {(deadline - time.time()) / 60:.0f} min left", flush=True)
    procs = []
    for k in range(shards):
        shard_env = dict(env, CUDA_VISIBLE_DEVICES=str(k)) if gpus > 1 else env
        procs.append(subprocess.Popen(
            [str(python), "-B", "-m", "nnunet_comparison.kaggle_sheet_inference", "--assets", str(assets),
             "--manifest", str(args.manifest.resolve()), "--masks", str(masks), "--shard", str(k),
             "--shards", str(shards), "--threads", str(max(1, (os.cpu_count() or 4) // shards)),
             "--deadline", str(deadline - 120)], env=shard_env, cwd=out))
    codes = []
    for p in procs:
        try:
            codes.append(p.wait(timeout=max(1, deadline - 60 - time.time())))
        except subprocess.TimeoutExpired:
            p.kill()
            codes.append("timeout")
    if any(c != 0 for c in codes):
        raise RuntimeError(f"Inference shards failed: {codes}")
    invoke([python, "-B", "-m", "nnunet_comparison.kaggle_sheet_inference", "--archive", "--manifest",
            args.manifest.resolve(), "--masks", masks, "--out", out])


if __name__ == "__main__":
    main()
