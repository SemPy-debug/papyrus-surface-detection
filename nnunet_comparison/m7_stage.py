"""Fetch and verify the Scroll Prize M7 reference from one immutable revision."""
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from urllib.request import Request, urlopen

from scrollsurf.data import atomic_writer

REPO = "scrollprize/surface_m7_nnunet"
REVISION = "cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20"
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
WEIGHTS = "fold_0/checkpoint_best.pth"
FILES = {
    "README.md": (2816, "aeab2dde2e2097d07ece17a6e34f0e8b2ea52945e209cc9f4f048a0887a78bf7"),
    "dataset.json": (244, "19b98ea3ce06e35f45afe0bb256d94f889af6b87a037e7024762c4eb5c3eb15e"),
    "dataset_fingerprint.json": (107325, "a6f951cf390f329a37fa46092281ebf4176158c7da3e9d8e36a91fd7c060ae65"),
    "plans.json": (10751, "5358b6973982815b727384d8ed3d6ef86db047c07ff00d85f8ae390f07c49fbc"),
    WEIGHTS: (820473701, "17465b77591b794638e671f1a9f79c4cf1e79821f302e6fc235e3725e5da7d7e"),
}


def valid(path, name):
    length, checksum = FILES[name]
    if not path.is_file() or path.stat().st_size != length:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == checksum


def stage(root, workers=4, metadata_only=False):
    from filelock import FileLock
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".stage.lock")):
        _stage(root, workers, metadata_only)


def _stage(root, workers, metadata_only):
    for name in FILES:
        if name == WEIGHTS:
            continue
        out = root / name
        if valid(out, name):
            continue
        with urlopen(BASE + name, timeout=60) as response:
            data = response.read()
        if (len(data), hashlib.sha256(data).hexdigest()) != FILES[name]:
            raise ValueError(f"Metadata digest mismatch for {name}")
        with atomic_writer(out, "wb") as f:
            f.write(data)
    if metadata_only or valid(root / WEIGHTS, WEIGHTS):
        return
    size, checksum = FILES[WEIGHTS]
    segment = 8 * 1024**2
    cache = root / ".download" / checksum
    cache.mkdir(parents=True, exist_ok=True)
    offsets = list(range(0, size, segment))

    def fetch(offset):
        end = min(size, offset + segment) - 1
        out = cache / str(offset)
        if out.exists() and out.stat().st_size == end - offset + 1:
            return out
        for attempt in range(4):
            try:
                req = Request(BASE + WEIGHTS + f"?chunk={offset}-{end}", headers={"Range": f"bytes={offset}-{end}"})
                with urlopen(req, timeout=90) as r:
                    if r.status != 206 or r.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}":
                        raise ValueError(f"Server returned an unexpected range for {offset}")
                    with atomic_writer(out, "wb") as f:
                        while piece := r.read(256*1024):
                            f.write(piece)
                        if f.tell() != end - offset + 1:
                            raise IOError("Partial transfer")
                return out
            except OSError as exc:
                if attempt == 3:
                    raise
                print(f"Retrying chunk {offset} after {type(exc).__name__}", flush=True)
                time.sleep(2**attempt)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(fetch, offsets), 1):
            if i % 10 == 0:
                print(f"{i}/{len(offsets)} verified-size chunks", flush=True)
    digest = hashlib.sha256()
    with atomic_writer(root / WEIGHTS, "wb") as f:
        for offset in offsets:
            with (cache / str(offset)).open("rb") as part:
                while block := part.read(1024**2):
                    digest.update(block)
                    f.write(block)
        if digest.hexdigest() != checksum or f.tell() != size:
            raise ValueError("Assembled checkpoint digest mismatch. Re-fetch chunks in a fresh model directory.")
    # Remove only the generated, verified chunk files after successful atomic publication.
    for offset in offsets:
        (cache / str(offset)).unlink(missing_ok=True)
    print(f"Verified {size} bytes: {root / WEIGHTS}", flush=True)
