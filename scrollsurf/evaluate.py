"""Evaluate whole TIFF predictions using Kaggle's official Vesuvius v15 scorer."""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RESOURCE = "https://www.kaggle.com/datasets/sohier/vesuvius-metric-resources/versions/15"
METRICS = ("composite", "toposcore", "surface_dice", "voi_score")
# Install folder of the official scorer (tools/setup_metric.sh); METRIC_DIR (see env.example) overrides the default.
METRIC_DIR = Path(os.environ.get("METRIC_DIR") or ROOT / "work" / "metric")
CONFIG = {
    "dims": (0, 1, 2), "spacing": (1.0, 1.0, 1.0), "surface_tolerance": 2.0,
    "voi_connectivity": 26, "voi_transform": "one_over_one_plus", "voi_alpha": 0.3,
    "combine_weights": (0.30, 0.35, 0.35), "fg_threshold": None,
    "ignore_label": 2, "ignore_mask": None,
}


def json_digest(value):
    canonical = json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def score_volume(prediction, truth):
    """Return official scores plus the underlying topology correspondence counts."""
    import numpy as np
    from topometrics.leaderboard import compute_leaderboard_score

    if truth.ndim != 3 or prediction.shape != truth.shape:
        raise ValueError(f"Prediction shape {prediction.shape} must match 3D label {truth.shape}")
    if prediction.dtype != truth.dtype:
        raise ValueError(f"Prediction dtype {prediction.dtype} must match label dtype {truth.dtype}")
    if not np.issubdtype(truth.dtype, np.integer):
        raise ValueError("Expected integer TIFF masks")
    if any(int(plane.min()) < 0 or int(plane.max()) > 2 for plane in truth):
        raise ValueError("Labels must use 0 for background, 1 for surface and 2 for ignored voxels")
    if any(int(plane.min()) < 0 or int(plane.max()) > 1 for plane in prediction):
        raise ValueError("Predictions must contain only binary values 0 and 1")
    report = compute_leaderboard_score(predictions=prediction, labels=truth, **CONFIG)
    scores = {
        "composite": float(np.clip(report.score, 0.0, 1.0)),
        "toposcore": float(report.topo.toposcore),
        "surface_dice": float(report.surface_dice),
        "voi_score": float(report.voi.voi_score),
    }
    if not all(np.isfinite(value) for value in scores.values()):
        raise ValueError(f"Non-finite official result: {scores}")
    return {
        **scores,
        "voi_split": float(report.voi.voi_split),
        "voi_merge": float(report.voi.voi_merge),
        "topology_by_dimension": {
            str(dimension): {"matched": int(matched), "predicted": int(predicted), "truth": int(target)}
            for dimension, (matched, predicted, target) in report.topo.counts_by_dim.items()
        },
    }


def in_metric_environment(args):
    """Use the dedicated Linux build from a regular Linux or Windows training environment."""
    expected = METRIC_DIR / "venv" / "bin" / "python"
    if sys.platform != "win32" and Path(sys.prefix).absolute() == expected.parents[1]:
        return True
    paths = [str(path.resolve()) for path in (args.manifest, args.predictions, args.output)]
    command = [str(expected)]
    if sys.platform == "win32":
        prefix = ["wsl", "--distribution", os.environ.get("SCROLLSURF_WSL_DISTRO", "Ubuntu")]

        def linux_path(path):
            return subprocess.check_output([*prefix, "--exec", "wslpath", "-a", "-u", str(path)],
                                           text=True).strip()

        linux_root = linux_path(ROOT)
        paths = [linux_path(path) for path in paths]
        command = [*prefix, "--cd", linux_root, "--exec", f"{linux_root}/work/metric/venv/bin/python"]
    elif not expected.is_file():
        raise SystemExit("Install the official metric from the project directory with bash tools/setup_metric.sh")
    cmd_args = ["-m", "scrollsurf.evaluate", "--manifest", paths[0], "--predictions", paths[1],
                "--output", paths[2], "--split", args.split]
    if args.no_cache:
        cmd_args.append("--no-cache")
    if sys.platform == "win32":
        raise SystemExit(subprocess.call([*command, *cmd_args]))
    os.execv(str(expected), [*command, *cmd_args])


def score_or_resume(label_path, prediction_path, settings, cache_dir, force=False):
    from .data import read_volume, write_json

    with open(label_path, "rb") as label, open(prediction_path, "rb") as prediction:
        identity = {
            "settings": settings,
            "label_sha256": hashlib.file_digest(label, "sha256").hexdigest(),
            "prediction_sha256": hashlib.file_digest(prediction, "sha256").hexdigest(),
        }
        key = json_digest(identity)
        receipt_path = cache_dir / f"{key}.json"
        if not force and receipt_path.is_file():
            try:
                saved = json.loads(receipt_path.read_text(encoding="utf-8"))
                if not isinstance(saved, dict):
                    raise ValueError("Invalid metric receipt")
                checksum = saved.pop("receipt_sha256")
                if saved["identity"] == identity and json_digest(saved) == checksum:
                    return {**saved["scores"], "elapsed_seconds": saved["elapsed_seconds"],
                            "cache_hit": True, "receipt_key": key}
            except (ValueError, KeyError, TypeError):
                pass  # Rebuild a stale or interrupted receipt from the actual masks.
        start = time.monotonic()
        label.seek(0)
        prediction.seek(0)
        scores = score_volume(read_volume(prediction), read_volume(label))
        elapsed = round(time.monotonic() - start, 2)
        record = {"identity": identity, "scores": scores, "elapsed_seconds": elapsed}
        write_json(receipt_path, {**record, "receipt_sha256": json_digest(record)})
        return {**scores, "elapsed_seconds": elapsed, "cache_hit": False, "receipt_key": key}


def evaluate(args):
    import resource
    from .data import read_manifest, read_volume, safe_id, write_json
    from topometrics import leaderboard
    from topometrics._bm_loader import load_betti_matching

    resource_manifest = METRIC_DIR / "vendor" / "SHA256SUMS"
    with resource_manifest.open("rb") as source:
        resource_hash = hashlib.file_digest(source, "sha256").hexdigest()
    pinned = (ROOT / "tools" / "setup_metric_v15.sha256").read_text(encoding="utf-8")
    if hashlib.sha256(pinned.encode()).hexdigest() != resource_hash:
        raise ValueError("Installed scorer resources do not match the pinned v15 manifest")
    installed = Path(leaderboard.__file__).resolve().parent
    for line in pinned.splitlines():
        expected_hash, filename = line.split("  ", 1)
        if filename.startswith("topological-metrics-kaggle/src/topometrics/") and filename.endswith(".py"):
            with (installed / Path(filename).name).open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != expected_hash:
                    raise ValueError(f"Official metric source changed: {filename}")
    with open(load_betti_matching().__file__, "rb") as extension:
        native_hash = hashlib.file_digest(extension, "sha256").hexdigest()
    adapter = inspect.getsource(score_volume) + inspect.getsource(read_volume)
    settings = {
        "version": 15, "resources_sha256": resource_hash, "native_extension_sha256": native_hash,
        "adapter_sha256": hashlib.sha256(adapter.encode()).hexdigest(),
        "parameters": json.loads(json.dumps(CONFIG)), "topology_tiling": [2, 2, 2],
    }
    rows = read_manifest(args.manifest, args.split)
    if not rows:
        raise ValueError(f"No volumes in manifest split {args.split!r}")
    per_volume = []
    for row in rows:
        sample = row["id"]
        if not safe_id(sample):
            raise ValueError(f"Unsafe volume ID {sample!r}")
        source = args.predictions / f"{sample}.tif"
        scores = score_or_resume(row["label"], source, settings, METRIC_DIR / "score-cache", args.no_cache)
        per_volume.append({"id": sample, "scroll_id": row["scroll_id"], **scores})
        status = "cached" if scores["cache_hit"] else "computed"
        print(f"{sample}: {scores['composite']:.6f} ({status})", flush=True)
    means = {key: sum(row[key] for row in per_volume) / len(per_volume) for key in METRICS}
    write_json(args.output, {
        "evaluator": "Official Kaggle Vesuvius Metric Resources", "resource_version": 15,
        "resource_url": RESOURCE, "resources_sha256": resource_hash, "parameters": CONFIG,
        "adapter_sha256": settings["adapter_sha256"], "native_extension_sha256": native_hash,
        "topology_tiling": [2, 2, 2], "split": args.split, "number_of_volumes": len(per_volume),
        "per_volume": per_volume, "means": means,
        "process_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    })
    print(f"Mean over {len(per_volume)} volume(s): {means}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--no-cache", action="store_true", help="Recompute each case and refresh its receipt")
    args = parser.parse_args()
    in_metric_environment(args)
    os.environ["TMPDIR"] = str(METRIC_DIR / "tmp")
    os.environ["XDG_CACHE_HOME"] = str(ROOT / ".cache" / "metric")
    import fcntl

    # Full-resolution topology can exceed 5 GiB for one case. Serialize callers sharing this workspace.
    with (METRIC_DIR / "evaluate.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evaluate(args)


if __name__ == "__main__":
    main()
