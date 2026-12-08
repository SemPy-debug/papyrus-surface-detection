"""Data I/O for papyrus surface segmentation. Arrays follow (z, y, x) order."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import io
import os
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageSequence


FIELDS = ("id", "scroll_id", "split", "image", "label")
PUBLIC_IDS = tuple(f"sample_{n:05d}" for n in range(1, 5))
PUBLIC_BASE = "https://huggingface.co/buckets/scrollprize/datasets/resolve/surfaces/kaggle"
DATA_CATALOG = "https://scrollprize.org/data_datasets"
LICENSE = "https://dl.ash2txt.org/LICENSE.txt"


def read_volume(path: str | Path | BinaryIO) -> np.ndarray:
    """Read grayscale TIFF pages in order. Small files use one sequential disk read."""
    source = path
    if isinstance(path, (str, Path)):
        location = Path(path)
        # Page-directory lookups and LZW decoding can interleave disk seeks.
        # Larger scans stay on disk to bound the extra host-memory allocation.
        if location.stat().st_size <= 64 * 1024**2:
            source = io.BytesIO(location.read_bytes())
    with Image.open(source) as image:
        if image.format != "TIFF":
            raise ValueError(f"Expected TIFF: {path}")
        first = np.asarray(image)
        if first.ndim != 2:
            raise ValueError(f"Expected grayscale TIFF pages: {path}")
        volume = np.empty((image.n_frames, *first.shape), dtype=first.dtype)
        for index, frame in enumerate(ImageSequence.Iterator(image)):
            page = np.asarray(frame)
            if page.shape != first.shape or page.dtype != first.dtype:
                raise ValueError(f"Inconsistent TIFF geometry or dtype at page {index}: {path}")
            volume[index] = page
    return volume


def normalize_volume(volume: np.ndarray) -> np.ndarray:
    """Per-volume 1st/99th percentile clipping; constant volumes map to zero."""
    low, high = np.percentile(volume, (1, 99))
    result = volume.astype(np.float32, copy=True)
    if high <= low:
        result.fill(0)
        return result
    np.subtract(result, low, out=result)
    np.divide(result, high - low, out=result)
    return np.clip(result, 0, 1, out=result)


def read_manifest(path: str | Path, split: str | None = None) -> list[dict[str, str]]:
    """Return validated rows with absolute paths, optionally filtered by split."""
    path = Path(path).resolve()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not set(FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError(f"Required manifest columns {FIELDS}: {path}")
        rows = list(reader)
    seen = set()
    group_splits = {}
    for row in rows:
        sample = row["id"]
        if not sample or sample in seen:
            raise ValueError(f"Missing or duplicate id {sample!r} in {path}")
        seen.add(sample)
        if row["split"] not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split {row['split']!r} for {sample}")
        group = row["scroll_id"]
        if group and group_splits.setdefault(group, row["split"]) != row["split"]:
            raise ValueError(f"Scroll {group} appears in both splits")
        for key in ("image", "label"):
            source = (path.parent / row[key]).resolve()
            if not row[key] or not source.is_file():
                raise FileNotFoundError(f"{sample} {key}: {source}")
            row[key] = str(source)
    if split is not None and split not in {"train", "val", "test"}:
        raise ValueError("split must be train, val or test")
    return [row for row in rows if split is None or row["split"] == split]


@contextmanager
def atomic_writer(target: Path, mode: str, **kwargs) -> Iterator:
    """Publish only a finished file, leaving any existing one usable on failure."""
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, filename = tempfile.mkstemp(dir=target.parent, suffix=".part")
    try:
        with os.fdopen(descriptor, mode, **kwargs) as handle:
            yield handle
        os.replace(filename, target)
    finally:
        Path(filename).unlink(missing_ok=True)


def write_json(path: Path, obj: dict) -> None:
    with atomic_writer(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(obj, handle, indent=2)
        handle.write("\n")


def write_manifest(path: Path, rows: list[dict]) -> None:
    with atomic_writer(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            output = row.copy()
            for key in ("image", "label"):
                try:
                    output[key] = Path(os.path.relpath(row[key], path.parent)).as_posix()
                except ValueError:  # Windows paths on separate drives.
                    output[key] = str(Path(row[key]).resolve())
            writer.writerow(output)


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def safe_id(sample: str) -> bool:
    return bool(sample) and all(c.isascii() and (c.isalnum() or c in "_-") for c in sample)


def select_validation(rows: list[dict], fraction: float, seed: int, reserve: int = 1) -> set[str]:
    """Choose entire scrolls for a holdout near the requested volume fraction."""
    if not 0 < fraction < 1:
        raise ValueError("Validation fraction must be between 0 and 1")
    groups = Counter(row["scroll_id"] for row in rows)
    if len(groups) < 2:
        raise ValueError("Scroll-grouped evaluation requires at least two eligible scroll IDs")
    target = len(rows) * fraction
    order = sorted(groups, key=lambda group: hashlib.sha256(f"{seed}/{group}".encode()).digest())
    # One representative subset per possible number of volumes. Avoids a single
    # large scroll dominating a holdout when a combination of small scrolls fits.
    choices = {0: ()}
    for group in order:
        for count, chosen in list(choices.items()):
            candidate = (*chosen, group)
            total = count + groups[group]
            if len(candidate) <= len(groups) - reserve and (total not in choices or len(candidate) < len(choices[total])):
                choices[total] = candidate
    best = min((count for count in choices if 0 < count < len(rows)),
               key=lambda count: (abs(count - target), count))
    return set(choices[best])


def prepare(root: Path, output: Path, fraction: float, seed: int, test_fraction: float = 0.20) -> dict:
    """Create a reproducible split from a competition's train.csv and TIFFs."""
    root, output = root.resolve(), output.resolve()
    source = root / "train.csv"
    if source == output:
        raise ValueError("The output must be a new manifest, distinct from train.csv")
    rows, seen, deprecated = [], set(), []
    with source.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"id", "scroll_id"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"Expected id,scroll_id in {source}")
        for raw in reader:
            sample, group = raw["id"].strip(), raw["scroll_id"].strip()
            if not safe_id(sample) or sample in seen or not group:
                raise ValueError(f"Invalid or duplicate sample or missing scroll: {sample!r}, {group!r}")
            seen.add(sample)
            image = root / "train_images" / f"{sample}.tif"
            label = root / "train_labels" / f"{sample}.tif"
            if not image.is_file() and not label.is_file():
                old_image = root / "deprecated_train_images" / image.name
                old_label = root / "deprecated_train_labels" / label.name
                if old_image.is_file() and old_label.is_file():
                    deprecated.append(sample)
                    continue
            if not image.is_file() or not label.is_file():
                raise FileNotFoundError(f"Incomplete active image/label pair for {sample}: {image}, {label}")
            rows.append(dict(id=sample, scroll_id=group, split="", image=image, label=label))
    groups = {row["scroll_id"] for row in rows}
    if not (0 <= test_fraction < 1 and 0 < fraction < 1 - test_fraction):
        raise ValueError("Validation and test fractions must leave a positive training fraction")
    if test_fraction and len(groups) < 3:
        raise ValueError("A scroll-grouped three-way split requires three active scrolls. Use --test-fraction 0 for development only.")
    if test_fraction:
        # Reserve one training and one validation scroll when selecting the test group(s).
        test_groups = select_validation(rows, test_fraction, seed + 1, reserve=2)
    else:
        test_groups = set()
    remaining = [row for row in rows if row["scroll_id"] not in test_groups]
    val_groups = select_validation(remaining, min(.999, fraction * len(rows) / len(remaining)), seed)
    for row in rows:
        row["split"] = "test" if row["scroll_id"] in test_groups else "val" if row["scroll_id"] in val_groups else "train"
    rows.sort(key=lambda row: row["id"])
    write_manifest(output, rows)
    summary = {
        "policy": "Whole scrolls held out; closest attainable fraction by active volume count.",
        "requested_validation_fraction": fraction, "seed": seed,
        "validation_scrolls": sorted(val_groups), "local_test_scrolls": sorted(test_groups),
        "requested_test_fraction": test_fraction,
        "counts": dict(Counter(row["split"] for row in rows)),
        "excluded_deprecated_ids": deprecated,
        "train_csv_sha256": digest(source)
    }
    write_json(output.with_name(f"{output.stem}.split.json"), summary)
    return summary


def inspect_manifest(manifest: Path, output: Path, reveal_test: bool = False) -> dict:
    """Decode each complete TIFF and record shape, dtype, hashes and label counts."""
    manifest, output = manifest.resolve(), output.resolve()
    if output == manifest:
        raise ValueError("Inspection output must differ from the input manifest")
    rows = read_manifest(manifest)
    if not rows:
        raise ValueError("Cannot inspect an empty manifest")
    cases = []
    for row in rows:
        image_path, label_path = Path(row["image"]), Path(row["label"])
        if row["split"] == "test" and not reveal_test:
            cases.append(sealed_header(row))
            continue
        volume = read_volume(image_path)
        labels = read_volume(label_path)
        if volume.shape != labels.shape:
            raise ValueError(f"{row['id']}: image {volume.shape} and label {labels.shape} differ")
        if volume.dtype.kind not in "uif" or labels.dtype.kind not in "uib":
            raise ValueError(f"{row['id']}: unsupported image/label dtype {volume.dtype}/{labels.dtype}")
        if not np.isfinite(volume).all():
            raise ValueError(f"{row['id']}: non-finite image intensities")
        values, counts = np.unique(labels, return_counts=True)
        if any(int(value) not in (0, 1, 2) for value in values):
            raise ValueError(f"{row['id']}: unexpected label codes {values}")
        cases.append({
            "id": row["id"], "split": row["split"], "scroll_id": row["scroll_id"] or None,
            "shape_zyx": list(volume.shape), "image_dtype": str(volume.dtype),
            "label_dtype": str(labels.dtype), "image_range": [volume.min().item(), volume.max().item()],
            "label_counts": {str(v): int(n) for v, n in zip(values, counts)},
            "image_bytes": image_path.stat().st_size, "label_bytes": label_path.stat().st_size,
            "image_sha256": digest(image_path), "label_sha256": digest(label_path)
        })
    summary = {"volume_count": len(cases), "cases": cases}
    write_json(output, summary)
    return summary


def download_files(root: Path, pins: dict[str, str]) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor

    def get_file(item: tuple[str, str]) -> dict:
        relpath, expected = item
        target = root / relpath
        url = f"{PUBLIC_BASE}/{relpath}?download=true"
        if not target.is_file() or digest(target) != expected:
            for attempt in range(3):
                try:
                    request = Request(url, headers={"User-Agent": "vesuvius-surface-data/1"})
                    with urlopen(request, timeout=180) as source, atomic_writer(target, "wb") as handle:
                        checksum = hashlib.sha256()
                        while block := source.read(1024 * 1024):
                            checksum.update(block)
                            handle.write(block)
                        if checksum.hexdigest() != expected:
                            raise ValueError(f"Checksum mismatch for {relpath}; check organizer source")
                    break
                except (HTTPError, URLError, OSError, ValueError):
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
        return {"path": relpath, "url": url, "bytes": target.stat().st_size, "sha256": expected}

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(get_file, pins.items()))

def fetch_public(root: Path) -> dict:
    """Place the four organizer-published pairs in a private cache, verifying SHA-256."""
    root = root.resolve()
    files = download_files(root, PUBLIC_DIGESTS)
    manifest = root / "manifest.csv"
    rows = [dict(id=sample, scroll_id="", split="val" if sample == PUBLIC_IDS[-1] else "train",
                 image=root / "images" / f"{sample}.tif", label=root / "labels" / f"{sample}.tif")
            for sample in PUBLIC_IDS]
    write_manifest(manifest, rows)
    sources = {
        "name": "Vesuvius Challenge organizer-published surface-label Kaggle subset",
        "catalog": DATA_CATALOG,
        "source_tree": "https://huggingface.co/buckets/scrollprize/datasets/tree/surfaces/kaggle",
        "license": LICENSE,
        "original_data_citation": "Parsons et al., EduceLab-Scrolls, https://doi.org/10.48550/arXiv.2304.02084",
        "split_policy": "Three training volumes and one fixed whole-volume holdout. Source scroll identities are unavailable; this is not a scroll-grouped evaluation.",
        "files": files
    }
    write_json(root / "sources.json", sources)
    inspection = inspect_manifest(manifest, root / "inspection.json")
    return {"manifest": str(manifest), "volumes": inspection["volume_count"], "download_bytes": sum(f["bytes"] for f in files)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    fetch = subs.add_parser("fetch", help="Fetch and verify four real training image/mask pairs")
    fetch.add_argument("--root", type=Path, default=Path("data/public"))
    for name in ("blind", "extend"):
        subset = subs.add_parser(name, help="Fetch pinned local-test or additional development pairs")
        subset.add_argument("--root", type=Path, default=Path("data/blind" if name == "blind" else "data/extended"))
        subset.add_argument("--public-root", type=Path, default=Path("data/public"))
    audit = subs.add_parser("audit", help="Check unique scan IDs and full CT content across manifests")
    audit.add_argument("--manifests", nargs="+", type=Path, required=True)
    audit.add_argument("--output", type=Path, default=Path("data/scan-integrity.json"))
    prep = subs.add_parser("prepare", help="Create a scroll-grouped CSV from a Kaggle data root")
    prep.add_argument("--root", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--val-fraction", type=float, default=0.2)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--test-fraction", type=float, default=0.20)
    inspect = subs.add_parser("inspect", help="Decode and verify all pairs in a prepared CSV")
    inspect.add_argument("--manifest", type=Path, default=Path("data/public/manifest.csv"))
    inspect.add_argument("--output", type=Path)
    inspect.add_argument("--reveal-test", action="store_true", help="Inspect test label pixels after freezing the model")
    args = parser.parse_args()
    if args.command == "fetch":
        result = fetch_public(args.root)
    elif args.command in {"blind", "extend"}:
        result = fetch_extra(args.command, args.root, args.public_root)
    elif args.command == "audit":
        result = audit_manifests(args.manifests, args.output)
        result = {k: v for k, v in result.items() if k != "cases"}
    elif args.command == "prepare":
        result = prepare(args.root, args.output, args.val_fraction, args.seed, args.test_fraction)
    else:
        output = args.output or args.manifest.with_name("inspection.json")
        report = inspect_manifest(args.manifest, output, args.reveal_test)
        result = {"volumes": report["volume_count"], "inspection": str(output.resolve())}
    print(json.dumps(result, indent=2))


# SHA-256 of the exact organizer-hosted TIFF bytes verified during project setup.
PUBLIC_DIGESTS = {
    "images/sample_00001.tif": "f83e976cb32f58605d197c94660223a985fecf72b30b2f6395a5d6c5a8d25036",
    "images/sample_00002.tif": "e41defb153f87483e8c89ac50b08ca940954e0129d05b642af495f7d05589b8d",
    "images/sample_00003.tif": "8bb588b3de928398ff84f8342e6b243c37a4b880f41138de0d43f559d7f48553",
    "images/sample_00004.tif": "289b6ddd202a34453dacdb27a3c6d119f9a0a6c5dc00bffd8237c9fcd6dfcf8c",
    "labels/sample_00001.tif": "32a6e2e27ea9d6043e904c88dc391f230734f705707206fb0d96bb0ebbeebfa6",
    "labels/sample_00002.tif": "67a87899a6b190fd812e07c1ab3c2b929fd560dc1c51eeb0f131c6ae66662843",
    "labels/sample_00003.tif": "944748cd40a2d1c68e36d10af6897bca0fcc8608dc057b91cf661a7fcadfd5b7",
    "labels/sample_00004.tif": "b9ce8e33aa5b6331496bf3b4f659f4084202887bda96d58f02ea99e6ecbca2b0",
}



def sealed_header(row: dict) -> dict:
    """Inspect TIFF metadata and file hashes while leaving test label pixels sealed."""
    record = {"id": row["id"], "split": row["split"], "scroll_id": row["scroll_id"] or None,
              "label_pixels_read": False}
    shapes = []
    for key in ("image", "label"):
        path = Path(row[key])
        with Image.open(path) as source:
            if source.format != "TIFF" or len(source.getbands()) != 1:
                raise ValueError(f"Expected a grayscale TIFF: {path}")
            shape = [source.n_frames, source.height, source.width]
            record[f"{key}_mode"] = source.mode
            shapes.append(shape)
        record[f"{key}_sha256"] = digest(path)
        record[f"{key}_bytes"] = path.stat().st_size
    if shapes[0] != shapes[1]:
        raise ValueError(f"Image/label geometry differs: {row['id']}")
    record["shape_zyx"] = shapes[0]
    return record


def audit_manifests(manifests: list[Path], output: Path) -> dict:
    """Detect ID/content leakage across distinct splits; read only CT pixels."""
    observed, content, entries = {}, {}, []
    for manifest in manifests:
        for row in read_manifest(manifest):
            sample, split = row["id"], row["split"]
            image_hash = digest(Path(row["image"]))
            label_hash = digest(Path(row["label"]))
            if sample in observed:
                if observed[sample] == (split, image_hash, label_hash):
                    continue  # The expanded development CSV includes the four original IDs.
                raise ValueError(f"Duplicate ID with inconsistent split or bytes: {sample}")
            observed[sample] = (split, image_hash, label_hash)
            image = read_volume(row["image"])
            h = hashlib.sha256(f"{image.dtype}:{image.shape}:".encode())
            h.update(memoryview(np.ascontiguousarray(image)))
            voxel_hash = h.hexdigest()
            if voxel_hash in content:
                raise ValueError(f"Duplicate scan content: {row['id']} and {content[voxel_hash]}")
            content[voxel_hash] = sample
            entries.append({"id": sample, "split": split, "file_sha256": image_hash,
                            "geometry_dtype_voxel_sha256": voxel_hash})
    result = {"unique_ids": len(entries), "unique_decoded_scans": len(content),
              "counts": dict(Counter(x["split"] for x in entries)), "cases": entries,
              "test_label_pixels_read": False,
              "scope": "Unique complete CT arrays. Source scrolls and spatial overlap between distinct arrays are unknown in the organizer mirror."}
    write_json(output.resolve(), result)
    return result


def fetch_extra(command: str, root: Path, public_root: Path) -> dict:
    root, public_root = root.resolve(), public_root.resolve()
    if root == public_root:
        raise ValueError("Choose separate directories for development and local test")
    base_rows = read_manifest(public_root / "manifest.csv")
    pins = BLIND_DIGESTS if command == "blind" else EXTENDED_DIGESTS
    if not pins:
        raise RuntimeError("Subset acquisition is still in progress")
    all_images = [v for group in (PUBLIC_DIGESTS, EXTENDED_DIGESTS, BLIND_DIGESTS)
                  for k, v in group.items() if k.startswith("images/")]
    if len(all_images) != len(set(all_images)):
        raise ValueError("A pinned image checksum appears in multiple source files")
    files = download_files(root, pins)
    ids = sorted(Path(path).stem for path in pins if path.startswith("images/"))
    rows = [] if command == "blind" else base_rows.copy()
    for sample in ids:
        split = "test" if command == "blind" else "val" if sample == "sample_00010" else "train"
        rows.append({"id": sample, "scroll_id": "", "split": split,
                     "image": root / "images" / f"{sample}.tif", "label": root / "labels" / f"{sample}.tif"})
    manifest = root / "manifest.csv"
    write_manifest(manifest, rows)
    write_json(root / "sources.json", {
        "catalog": DATA_CATALOG, "license": LICENSE,
        "original_data_citation": "Parsons et al., EduceLab-Scrolls, https://doi.org/10.48550/arXiv.2304.02084",
        "practice_split": "Fixed whole-volume split. Source scroll identities unavailable. Local test is distinct from Kaggle hidden test.",
        "files": files
    })
    inspection = inspect_manifest(manifest, root / "inspection.json")
    return {"manifest": str(manifest), "volumes": inspection["volume_count"], "source_bytes": sum(f["bytes"] for f in files)}


BLIND_DIGESTS = {
    "images/sample_00012.tif": "04063fd035fdef84af19069777d0167a0df2cc8c01ccfb8e4da03f1e97a1a148",
    "images/sample_00027.tif": "7cdd123b87b8a4d5fdb8b2b5bdc5a1f8796095fab30a8d2eafca22faa8e8230b",
    "images/sample_00043.tif": "f46445239987de9070a570954d97275dca8bce0f7a764d2070150883ab2f5aa5",
    "images/sample_00061.tif": "bc5deccaef94b10d2d5a4753a60f712bb1ebdd4c4526922bef62a0e84669dc60",
    "images/sample_00085.tif": "d5db69cfc3b0b313732c80f089344a8e05c06a99d10a2ba9a41e7cd05dbc1867",
    "labels/sample_00012.tif": "778f24e0006a3713050b471fb240749119fabdea73ce494009b2967088d347ba",
    "labels/sample_00027.tif": "3f2741190e049c56129c5b8314110644e9807c01e51a876e3e5264343901b5cb",
    "labels/sample_00043.tif": "21063718e58dfcf37f5560531352c7d6b9d7e535520a3ce838d7e15cb30246bb",
    "labels/sample_00061.tif": "08711bc69cf26cdc97151a4c4a8205a85f7bc21dfcc3b429e81a4149fbdade88",
    "labels/sample_00085.tif": "b8b1f17ce1d797b1a1be6ca5f103177d7158a016689779ecf611f1f2bac39ac6"
}
EXTENDED_DIGESTS = {
    "images/sample_00005.tif": "e27e9b2dc5e52f618276d31379493ece1f4d0ba49f9c2b6ee3f71bfe752bcc7f",
    "images/sample_00006.tif": "59d6fc3501adc1e0d69af932fa180c032aa0fd4a079216ed01166c91fc6c680a",
    "images/sample_00007.tif": "4f0c138f337a120de73e469fc2a2e27a18d21a3830ad87d9a3329f49239a6d7d",
    "images/sample_00008.tif": "dbb2b0c0ec6e3c20d097401a65c7e14d5c6f75db5300612ec4f4565e61d4e481",
    "images/sample_00009.tif": "ab9503200805066ac84b7cfa46d72e9bb42d28653ae72c8f98a3a2e81f962d53",
    "images/sample_00010.tif": "c32eca29379a90f138f1b772cd8e02a38afc76173b6237709b76a5ec62e49dc3",
    "labels/sample_00005.tif": "cda043f02047cfeaf7d039c686130837b95e7209b371b5d76ff8c5b33eb0613b",
    "labels/sample_00006.tif": "6cc1dba9ad645e24813672d19a95171146a2af1ddf18c60596649fc1ebd82ef8",
    "labels/sample_00007.tif": "d2a7108d427d25dde4b9e4fdc0bbe681c03518fb5c409272d17a215ee06e6500",
    "labels/sample_00008.tif": "1a4e4ad955a24d3d6ca3aa81ce879df51f065d0b5640674360737d17a1d86b06",
    "labels/sample_00009.tif": "41d3e44853bcad5a43648d944efc9ee46864157561d9291bcbb451de75b00be0",
    "labels/sample_00010.tif": "d052e0078ec34e9505830ab52960ae1f9ee9ae82b963a68b4a366d54b7e35824"
}

if __name__ == "__main__":
    main()
