"""Build real cp313 Linux wheels against published Kaggle GPU v174 package metadata."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tarfile
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = "https://gcr.io/v2/kaggle-gpu-images/python"
MANIFEST = "fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
RELEASE = "https://github.com/Kaggle/docker-python/releases/tag/v174-GPU-151618ddd491958a87b4badd21e5e9fb646f408ad4582dcdde1c331f53864d71"
LAYERS = {
    "backend-container/containers/requirements3_gpu.txt": "a5f14c23871af1f03b42e22fd7aed07e4175a1e6b6fb786b8d628caf683002f8",
    "colab_requirements.txt": "99b5c995e11e91cc7d51c5cef0e3d0625023f00c6db62045623c3f21a237c2d5"
}
PIN = re.compile(r"^([A-Za-z0-9_.-]+)==([^;\s#\\]+)$", re.MULTILINE)


def fetch(url, headers):
    with urlopen(Request(url, headers=headers), timeout=90) as f:
        return f.read()


def published_inventory(cache):
    token = json.loads(fetch("https://gcr.io/v2/token?service=gcr.io&scope=repository:kaggle-gpu-images/python:pull", {}))["token"]
    auth = {"Authorization": "Bearer " + token}
    raw = fetch(REGISTRY + "/manifests/sha256:" + MANIFEST,
                {**auth, "Accept": "application/vnd.docker.distribution.manifest.v2+json"})
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("Public v174 manifest differs from the pin")
    metadata = json.loads(raw)
    layers = {v["digest"].split(":")[1]: v["size"] for v in metadata["layers"]}
    packages = {}
    for path, digest in LAYERS.items():
        blob = cache / (digest + ".tar.gz")
        if not blob.exists():
            blob.write_bytes(fetch(REGISTRY + "/blobs/sha256:" + digest, auth))
        content = blob.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest or len(content) != layers[digest]:
            raise ValueError(f"Published layer checksum failed for {path}")
        with tarfile.open(fileobj=io.BytesIO(content), mode="r:*") as archive:
            member = next(m for m in archive if m.name.lstrip("./") == path)
            text = archive.extractfile(member).read().decode("utf-8")
        (cache / Path(path).name).write_text(text, encoding="utf-8")
        packages.update({re.sub(r"[-_.]+", "-", n).lower(): v for n, v in PIN.findall(text)})
    # Kaggle adds SimpleITK above the Colab base. The GPU v174 release diff identifies its final version.
    packages["simpleitk"] = "2.5.7"
    if packages.get("torch") != "2.11.0+cu130" or packages.get("torchvision") != "0.26.0+cu130":
        raise ValueError("Unexpected published CUDA ABI pair")
    return packages, sum(layer["size"] for layer in metadata["layers"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lock", type=Path, help="Optional constraints.txt from a previous build")
    args = parser.parse_args()
    if (platform.system(), platform.machine(), sys.version_info[:2]) != ("Linux", "x86_64", (3, 13)):
        raise ValueError("Use a CPython 3.13 Linux x86_64 interpreter for this published target")
    work, out = args.work.resolve(), args.out.resolve()
    work.mkdir(parents=True, exist_ok=True)
    packages, compressed = published_inventory(work)
    projection = work / "resolver-metadata-only"
    projection.mkdir(exist_ok=True)
    # Isolated importlib metadata allows pip to distinguish preinstalled versions. No package code is simulated.
    for name, ver in packages.items():
        if name in {"pip", "setuptools", "wheel"}:
            continue
        dst = projection / f"{name.replace('-', '_')}-{ver}.dist-info"
        dst.mkdir(exist_ok=True)
        (dst / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {ver}\n", encoding="utf-8")
    protected = work / "protected.txt"
    protected.write_text("".join(f"{p}=={packages[p]}\n" for p in ("torch", "torchvision", "numpy", "scipy")),
                         encoding="utf-8")
    req = work / "request.txt"
    lines = [f"-c {protected}", f"-r {ROOT / 'nnunet_comparison/requirements.txt'}"]
    if args.lock:
        lines.append(f"-c {args.lock.resolve()}")
    req.write_text("\n".join(lines) + "\n", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(projection), "PIP_ONLY_BINARY": ":all:", "PIP_NO_BINARY": "nnunetv2",
           "MAX_JOBS": "1", "CMAKE_BUILD_PARALLEL_LEVEL": "1", "MAKEFLAGS": "-j1", "OMP_NUM_THREADS": "1",
           "SOURCE_DATE_EPOCH": "1794918312", "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
    subprocess.run([sys.executable, str(ROOT / "kaggle/prepare_nnunet_wheelhouse.py"), "--out", str(out),
                    "--requirements", str(req)], env=env, check=True)
    receipt = out / "nnunet-wheelhouse.json"
    info = json.loads(receipt.read_text())
    try:
        from packaging.tags import sys_tags
        from packaging.utils import parse_wheel_filename
    except ImportError:
        from pip._vendor.packaging.tags import sys_tags
        from pip._vendor.packaging.utils import parse_wheel_filename
    valid_tags = set(sys_tags())
    for whl in out.glob("*.whl"):
        if not valid_tags.intersection(parse_wheel_filename(whl.name)[-1]):
            raise ValueError(f"Wheel incompatible with CPython ABI: {whl.name}")
        with ZipFile(whl) as archive:
            if archive.testzip():
                raise ValueError(f"Invalid wheel CRC: {whl.name}")
    constraints = out / "constraints.txt"
    with constraints.open("a") as f:
        for name in ("numpy", "scipy"):
            f.write(f"{name}=={packages[name]}\n")
    info["sha256"][constraints.name] = hashlib.sha256(constraints.read_bytes()).hexdigest()
    info["base_projection"] = {"release": RELEASE, "public_image": "gcr.io/kaggle-gpu-images/python:v174",
        "public_manifest_sha256": MANIFEST, "config_source_layers": LAYERS, "compressed_image_bytes": compressed,
        "metadata_packages": len(packages), "protected": {n: packages[n] for n in ("torch","torchvision","numpy","scipy")},
        "validation": "CPython 3.13/x86_64 wheel tags, ZIP CRC and offline pip dry-run against projected package metadata",
        "container_executed": False, "cuda_execution_verified": False}
    receipt.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info["base_projection"], indent=2))


if __name__ == "__main__":
    main()
