"""Fetch the pinned public Kaggle metric source tree and its Linux CPython 3.11 wheels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import time
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


VERSION = 15
BASE = "https://www.kaggle.com/api/v1/datasets"
DATASET = "sohier/vesuvius-metric-resources"
QUERY = urlencode({"datasetVersionNumber": VERSION})
PIN = Path(__file__).with_name("setup_metric_v15.sha256")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_url(url, headers=None):
    headers = {"User-Agent": "ScrollSurface-metric-setup/1.0", **(headers or {})}
    return urlopen(Request(url, headers=headers), timeout=45)


def download(url, partial, size):
    # Short ranges also work on proxies that stall on multi-megabyte transfers.
    chunk = 256 * 1024
    if size <= 4 * 1024 * 1024:
        with partial.open("wb") as output:
            with read_url(url) as response:
                shutil.copyfileobj(response, output)
        return

    def read_part(start):
        end = min(size - 1, start + chunk - 1)
        for attempt in range(3):
            try:
                with read_url(url, {"Range": f"bytes={start}-{end}"}) as response:
                    if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise ValueError(f"Unexpected byte range for {partial.name}")
                    data = response.read()
                if len(data) != end - start + 1:
                    raise OSError(f"Incomplete range in {partial.name}")
                return data
            except (OSError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

    completed = partial.stat().st_size if partial.is_file() else 0
    start = (min(completed, size) // chunk) * chunk
    with partial.open("r+b" if partial.is_file() else "wb") as output:
        output.seek(start)
        output.truncate()
        with ThreadPoolExecutor(max_workers=4) as downloader:
            for data in downloader.map(read_part, range(start, size, chunk)):
                output.write(data)


def fetch_file(directory, entry, expected):
    key, size = entry["name"], int(entry["totalBytes"])
    relative = Path(key)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unexpected resource path: {key}")
    target = directory / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.stat().st_size != size or sha256_file(target) != expected:
        url = f"{BASE}/download/{DATASET}/{quote(key, safe='')}?{QUERY}"
        partial = target.with_suffix(target.suffix + ".partial")
        for attempt in range(4):
            try:
                download(url, partial, size)
                if partial.stat().st_size != size:
                    raise ValueError(f"Unexpected response size for {key}: {partial.stat().st_size}, expected {size}")
                if sha256_file(partial) != expected:
                    partial.unlink()
                    raise ValueError(f"SHA-256 mismatch for {key}")
                partial.replace(target)
                break
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    manifest = PIN.read_text(encoding="utf-8")
    checksums = {}
    for line in manifest.splitlines():
        digest, key = line.split("  ", 1)
        checksums[key] = digest
    missing = {key for key, value in checksums.items()
               if not (args.directory / key).is_file() or sha256_file(args.directory / key) != value}
    if missing:
        with read_url(f"{BASE}/list/{DATASET}?pageSize=1000&{QUERY}") as response:
            metadata = json.load(response)
        entries = metadata["datasetFiles"]
        if metadata.get("hasNextPageToken") or {entry["name"] for entry in entries} != set(checksums):
            raise RuntimeError("The v15 resource listing differs from the pinned manifest")
        needed = [entry for entry in entries if entry["name"] in missing]
        with ThreadPoolExecutor(max_workers=5) as executor:
            list(executor.map(lambda entry: fetch_file(args.directory, entry, checksums[entry["name"]]), needed))
    installed_manifest = args.directory / "SHA256SUMS"
    if not installed_manifest.is_file() or installed_manifest.read_bytes() != manifest.encode():
        pending = installed_manifest.with_suffix(".partial")
        pending.write_text(manifest, encoding="utf-8", newline="\n")
        pending.replace(installed_manifest)
    print(f"Verified {len(checksums)} pinned resources. SHA256SUMS digest {hashlib.sha256(manifest.encode()).hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
