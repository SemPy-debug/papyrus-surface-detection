#!/usr/bin/env python3
"""Helpers of the test kit. scripts/test_model.sh and scripts/check_env.sh call them; each step can also be run alone.

    python scripts/testkit.py plan     --choice FILE --out OUT [--mirror keep|on|off] [--dry-run] [--sums FILE]
    python scripts/testkit.py inputs   --out OUT --manifest CSV [ID ...]      (or --images DIR: CTs without labels)
    python scripts/testkit.py masks    --out OUT --prob DIR                   (post-process saved probabilities)
    python scripts/testkit.py closed-check --out OUT --shipped CLOSED_MANIFEST
    python scripts/testkit.py score    --manifest CSV --masks DIR --labels raw|hole-filled|sheet-wise --output FILE
                                       [--workers N]
    python scripts/testkit.py report   --out OUT [--expected configs/expected_scores.csv|FILE|none] [--tol 0.001]
    python scripts/testkit.py expected --plan OUT/plan.json --entry LABELS:SOURCE [--entry ...] --output FILE
    python scripts/testkit.py sums     [--file weights/SHA256SUMS] [--base DIR]   (DIR: where the listed paths start)
    python scripts/testkit.py env | metric | data                             (checks used by check_env.sh)

Inference choices accepted by `plan` (the same inputs as tools/final/build_from_choice.sh and the Kaggle notebook):
  final_choice.json   written by train/transition_ft.sh: "models" (nnU-Net results folder "dir", "fold", "checkpoint"
                      = file name in dir/fold_N or an absolute path, "weight"), "step", "mirror", "postprocess"
                      (a PostConfig; null = configs/postprocess/m7_med15_lut_d2k.json), optional "fusion" (prob|logit)
  recipe.json         the recipe of an unpacked package from tools/stage_private_sheet.py (model folders relative to it)
  stage folder        a tools/stage_private_sheet.py build output (handoff.json + dataset/vesuvius-sheet-assets.zip)
  vesuvius-sheet-assets.zip
                      the package archive; every member is checked against its inventory, as the notebook checks it,
                      and the package's own code (code/nnunet_comparison) runs the inference
`plan` writes OUT/assets (recipe.json plus links to the model folders, or the unpacked package), the folder that
nnunet_comparison.kaggle_sheet_inference reads, and OUT/plan.json. The plan's "fingerprint" (checkpoint SHA-256 values,
folds, normalised weights, step, mirroring, fusion, canonical post-processing) identifies the scored configuration;
configs/expected_scores.csv records the fingerprint its scores belong to, so a run is only compared with scores of the
same configuration.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:   # direct calls find the repository's modules; a PYTHONPATH entry (a package's code) wins
    sys.path.append(str(REPO))
ARCHIVE, MARKER = "vesuvius-sheet-assets.zip", "vesuvius-sheet-assets.json"
DEFAULT_POST = REPO / "configs" / "postprocess" / "m7_med15_lut_d2k.json"
FIELDS = ("id", "scroll_id", "split", "image", "label")
LABELS = ("hole-filled", "raw")                 # hole-filled first: the primary labels (like the hidden test labels)
METRICS = ("composite", "toposcore", "surface_dice", "voi_score")
COUNTS = [(d, w) for d in ("0", "1", "2") for w in ("matched", "predicted", "truth")]
SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
PH, PH_END = "{" * 2, "}" * 2                   # template placeholder delimiters (kept out of the source text)


# ------------------------------------------------------------------------------------------------------------ utils
def die(msg: str, code: int = 2):
    print(f"testkit: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(code)


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".part")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict], fields) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def kit_folder(out: Path) -> bool:
    """OUT was written by test_model.sh (marker file) or by an earlier `plan` (plan.json)."""
    return (out / ".test_model").is_file() or (out / "plan.json").is_file()


def replace_dir(path: Path, ours: bool) -> None:
    """Remove a folder that an earlier step of this kit wrote, so the step starts clean; never delete another one."""
    if path.exists():
        if not ours and (not path.is_dir() or any(path.iterdir())):
            die(f"{path} exists and was not written by the test kit; choose another --out")
        shutil.rmtree(path)


def norm_labels(v: str) -> str:
    v = v.strip().lower()
    if v in ("closed", "hole-filled", "holefilled", "hole_filled", "filled"):
        return "hole-filled"
    if v in ("raw", "original"):
        return "raw"
    if v in ("sheet-wise", "sheetwise", "minfix"):     # tools/make_minfix_labels.py; scored only (testkit.py score)
        return "sheet-wise"
    die(f"unknown label version {v!r} (raw, hole-filled or sheet-wise)")


def short(path) -> str:
    """A path for printing and for files that ship: relative to the repository or the work folder when possible."""
    p = Path(path)
    for base, name in ((REPO, ""), (Path(os.environ.get("WORK_DIR", "/nonexistent")), "$WORK_DIR/"),
                       (Path.home(), "~/")):
        try:
            rel = p.absolute().relative_to(base.absolute())
            return f"{name}{rel}" if name else str(rel)
        except ValueError:
            continue
    return str(p)


class Checks:
    """[ OK ] / [WARN] / [FAIL] lines for check_env.sh; exit status 1 when a check failed."""

    def __init__(self):
        self.fail = 0

    def ok(self, msg):
        print(f"[ OK ] {msg}", flush=True)

    def warn(self, msg):
        print(f"[WARN] {msg}", flush=True)

    def bad(self, msg):
        self.fail += 1
        print(f"[FAIL] {msg}", flush=True)

    def done(self):
        raise SystemExit(1 if self.fail else 0)


# ----------------------------------------------------------------------------------------------- post-processing
def post_config(post: dict):
    from nnunet_comparison.sheet_postprocess import PostConfig
    return PostConfig.from_dict(post)


def post_canonical(post: dict) -> dict:
    """The tuner's canonical form (PostConfig.to_json: defaults of later options left out)."""
    return json.loads(post_config(post).to_json())


def post_key(post: dict) -> str:
    """Score-cache key of tune_postprocess/score_fixed: <cache>/<id>_<key>.json."""
    return hashlib.sha1(post_config(post).to_json().encode()).hexdigest()[:16]


def describe_post(post: dict) -> str:
    p = asdict(post_config(post))
    parts = [f"hysteresis {p['t_high']:g}/{p['t_low']:g}" if p["t_low"] < p["t_high"] else f"threshold {p['t_high']:g}"]
    if p["min_size"]:
        parts.append(f"dust {p['min_size']} ({p['dust_conn']}-conn.)" if p["dust_conn"] != 26 else f"dust {p['min_size']}")
    if p["median_iter"]:
        parts.append(f"majority x{p['median_iter']} (k {p['median_k']})")
    if p["topo_levels"]:
        parts.append(f"octant majority levels {list(p['topo_levels'])}")
    if p["thicken_p"] >= 0:
        parts.append(f"thicken p>={p['thicken_p']:g} x{p['thicken_iter']}")
    if p["split_core"] > 0:
        parts.append(f"bridge cut {p['split_core']:g}/{p['split_min']}")
    if p["plane_fill"]:
        parts.append(f"plane fill (tile {p['plane_tile']}, hole <= {p['plane_max_hole']})")
    if p["fill3d"]:
        parts.append("3-D hole fill")
    if p["close_r"] > 0:
        parts.append(f"closing r {p['close_r']:g}" + (" guarded" if p["close_guard"] else ""))
    if p["plug6"]:
        parts.append("6-neighbour plug")
    if p["lut_plug"]:
        parts.append("plug table")
    if p["dust_after"]:
        parts.append(f"final dust {p['dust_after']}")
    return ", ".join(parts)


# ----------------------------------------------------------------------------------------------------------- plan
def classify(src: Path):
    """(kind, file, handoff) for a choice argument."""
    if src.is_dir():
        if (src / "dataset" / ARCHIVE).is_file():
            return "package", src / "dataset" / ARCHIVE, src / "handoff.json"
        if (src / "recipe.json").is_file():
            return "recipe", src / "recipe.json", None
        die(f"{src}: neither recipe.json nor dataset/{ARCHIVE} found")
    if not src.is_file():
        die(f"choice not found: {src}")
    if src.suffix == ".zip":
        handoff = src.parent.parent / "handoff.json"
        return "package", src, handoff if handoff.is_file() else None
    try:
        data = read_json(src)
    except (ValueError, UnicodeDecodeError) as e:
        die(f"{src}: not a JSON choice file ({e})")
    if PH in json.dumps(data):
        die(f"{src} still holds template placeholders ({PH}...{PH_END}); use the filled-in choice")
    if "archive_sha256" in data:                     # handoff.json of a staged package
        return "package", src.parent / "dataset" / ARCHIVE, src
    if "schema" in data:
        return "recipe", src, None
    if "models" not in data:
        die(f"{src}: no 'models' list (expected final_choice.json, recipe.json or a package)")
    return "choice", src, None


def resolve_model_dir(d: str, weights: Path, work: Path) -> Path:
    """An nnU-Net results folder (plans.json, dataset.json, fold_N/). Absolute paths from another machine are looked up
    by their last three parts (results-<tag>/Dataset701_Papyrus/<trainer>__<plans>__<configuration>) under the weights
    and work folders, then by the folder name under the weights folder."""
    p = Path(d).expanduser()
    if p.is_absolute():
        tail = Path(*p.parts[-3:]) if len(p.parts) > 3 else Path(p.name)
        cands = [p, weights / tail, work / tail, weights / p.name]
    else:
        cands = [REPO / p, weights / p, work / p]
    for c in cands:
        if (c / "plans.json").is_file():
            return c.absolute()
    die("model folder not found; looked in:\n  " + "\n  ".join(str(c) for c in cands) +
        "\n(set WEIGHTS_DIR or WORK_DIR, or pass --choice with this machine's paths)")


def check_member_name(name: str) -> PurePosixPath:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts:
        die(f"unexpected package member {name!r}")
    return p


def verify_inventory(root: Path, check_hash: bool = True) -> dict:
    inv = read_json(root / MARKER)
    bad = []
    for name, entry in inv["members"].items():
        path = root / check_member_name(name)
        if not path.is_file() or path.stat().st_size != entry["bytes"] or (check_hash and sha256(path) != entry["sha256"]):
            bad.append(name)
    if bad:
        die(f"package members missing or changed: {bad[:5]}")
    return inv


def extract_package(archive: Path, dest: Path) -> dict:
    """Unpack like the notebook cell of tools/stage_private_sheet.py and check every member against the inventory."""
    with ZipFile(archive) as package:
        for info in package.infolist():
            name = check_member_name(info.filename)
            if info.is_dir():
                die(f"unexpected directory member {info.filename!r}")
            target = dest.joinpath(*name.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(info) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
    return verify_inventory(dest)


def env_versions() -> dict:
    out = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "tifffile"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            pass
    try:
        from importlib.metadata import version
        out["nnunetv2"] = version("nnunetv2")
        import torch
        out["torch"] = torch.__version__
        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001  (versions are informational)
        pass
    return out


def cmd_plan(a) -> None:
    src = Path(a.choice).expanduser().absolute()
    kind, path, handoff = classify(src)
    weights, work = Path(a.weights).absolute(), Path(a.work).absolute()
    out = Path(a.out).absolute() if a.out else None
    if not a.dry_run and out is None:
        die("--out is required unless --dry-run")
    assets = None if a.dry_run else out / "assets"
    if assets is not None:
        replace_dir(assets, kit_folder(out) or (assets / "recipe.json").is_file())
        assets.mkdir(parents=True)
    plan = {"source": short(src), "kind": kind, "created": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    models, post_source = [], None

    if kind == "choice":
        c = read_json(path)
        post = c.get("postprocess")
        post_source = "choice"
        if not post:
            post, post_source = read_json(DEFAULT_POST), f"default {short(DEFAULT_POST)} (the choice has none)"
            print(f"WARN: {src.name} has no tuned post-processing; using {short(DEFAULT_POST)}", flush=True)
        recipe = {"schema": 1, "models": [], "mirror": bool(c["mirror"]), "step": float(c["step"]),
                  "postprocess": post, "label": "test_model"}
        fusion = c.get("fusion", "prob")
        if fusion != "prob":
            recipe["fusion"] = fusion
        for i, m in enumerate(c["models"], 1):
            d = resolve_model_dir(m["dir"], weights, work)
            fold, ck = str(m["fold"]), str(m["checkpoint"])
            ck_path = Path(ck) if Path(ck).is_absolute() else d / f"fold_{fold}" / ck
            if Path(ck).is_absolute() and not ck_path.is_file() and (d / f"fold_{fold}" / Path(ck).name).is_file():
                ck_path = d / f"fold_{fold}" / Path(ck).name     # another machine's snapshot path, file in fold_N
            if not ck_path.is_file():
                die(f"model {i}: checkpoint not found: {ck_path}")
            for need in ("plans.json", "dataset.json"):
                if not (d / need).is_file():
                    die(f"model {i}: {d / need} missing")
            name = f"models/model_{i}"
            if assets is not None:
                link = assets / name
                if ck_path.parent == d / f"fold_{fold}":
                    link.parent.mkdir(parents=True, exist_ok=True)
                    link.symlink_to(d, target_is_directory=True)
                else:   # a checkpoint outside the results folder (e.g. a snapshot): staging copy, as build_from_choice.sh
                    (link / f"fold_{fold}").mkdir(parents=True)
                    shutil.copy(d / "plans.json", link)
                    shutil.copy(d / "dataset.json", link)
                    (link / f"fold_{fold}" / ck_path.name).symlink_to(ck_path.absolute())
            print(f"hashing model {i}: {short(ck_path)}", flush=True)
            models.append({"dir": short(d), "fold": fold, "checkpoint": short(ck_path) if Path(ck).is_absolute() else ck,
                           "weight": float(m["weight"]), "configuration": m.get("configuration", "?"),
                           "sha256": sha256(ck_path)})
            recipe["models"].append({"dir": name, "fold": fold, "checkpoint": ck_path.name, "weight": float(m["weight"])})
        plan["validation_candidate"] = c.get("validation_candidate", "")
        plan["code"] = str(REPO)
        plan["code_source"] = "repository"
    else:
        if kind == "package":
            if not path.is_file():
                die(f"package archive not found: {path}")
            if handoff is not None and Path(handoff).is_file():
                h = read_json(handoff)
                print(f"checking the archive against {short(handoff)}", flush=True)
                if sha256(path) != h["archive_sha256"]:
                    die(f"{path} does not match the archive_sha256 in {handoff}")
                plan["archive_sha256"] = h["archive_sha256"]
            if assets is None:
                with ZipFile(path) as z:
                    inv = json.loads(z.read(MARKER))
                    raw = z.read("recipe.json")
                if hashlib.sha256(raw).hexdigest() != inv["members"]["recipe.json"]["sha256"]:
                    die("recipe.json does not match the package inventory")
                recipe = json.loads(raw)
            else:
                print(f"unpacking {short(path)} and checking every member", flush=True)
                extract_package(path, assets)
                recipe = read_json(assets / "recipe.json")
            plan["label"] = recipe.get("label", "")
        else:
            root = path.parent
            if (root / MARKER).is_file():
                print(f"checking {short(root)} against its inventory", flush=True)
                verify_inventory(root)
            recipe = read_json(path)
            if assets is not None:      # links to the unpacked package; recipe.json is handled below
                for entry in root.iterdir():
                    if entry.name != "recipe.json":
                        (assets / entry.name).symlink_to(entry.absolute(), target_is_directory=entry.is_dir())
        post, post_source = recipe["postprocess"], "package recipe"
        fusion = recipe.get("fusion", "prob")
        base = assets if assets is not None else path.parent
        for i, m in enumerate(recipe["models"], 1):
            ck_rel = Path(m["dir"]) / f"fold_{m['fold']}" / m["checkpoint"]
            sha = m.get("source_sha256")
            if not sha and kind == "recipe":
                sha = sha256(base / ck_rel)
            models.append({"dir": m["dir"], "fold": str(m["fold"]), "checkpoint": m["checkpoint"],
                           "weight": float(m["weight"]), "configuration": m.get("configuration", "?"),
                           "trained_with": m.get("trained_with", ""), "epoch": m.get("epoch"),
                           "sha256": sha or "?"})
        code = (assets / "code") if assets is not None else None
        has_code = code is not None and (code / "nnunet_comparison" / "kaggle_sheet_inference.py").is_file()
        plan["code"] = str(code) if has_code else str(REPO)
        plan["code_source"] = "package" if has_code else "repository"

    mirror_recipe = bool(recipe["mirror"])
    mirror = {"keep": mirror_recipe, "on": True, "off": False}[a.mirror]
    overrides = {}
    if mirror != mirror_recipe:
        overrides["mirror"] = {"choice": mirror_recipe, "run": mirror}
        recipe["mirror"] = mirror
    if assets is not None:
        target = assets / "recipe.json"
        if kind == "choice" or overrides:     # a recipe written here (an override never touches the source folder)
            target.unlink(missing_ok=True)
            write_json(target, recipe)
        elif kind == "recipe":
            target.symlink_to(path.absolute())
        # a package without overrides keeps its unpacked, inventory-checked recipe.json
    total = sum(m["weight"] for m in models)
    plan.update({
        "models": models, "step": float(recipe["step"]), "mirror": mirror, "fusion": fusion, "overrides": overrides,
        "postprocess": post_canonical(post), "postprocess_description": describe_post(post),
        "postprocess_cache_key": post_key(post), "postprocess_source": post_source,
        "fingerprint": {"models": [{"sha256": m["sha256"], "fold": m["fold"], "weight": round(m["weight"] / total, 6)}
                                   for m in models],
                        "step": float(recipe["step"]), "mirror": mirror, "fusion": fusion,
                        "postprocess": post_canonical(post)},
        "environment": env_versions() if not a.dry_run else {},
    })
    print_plan(plan)
    if out is not None and not a.dry_run:
        write_json(out / "plan.json", plan)
    if a.sums:
        check_listed(plan, Path(a.sums))


def print_plan(plan: dict) -> None:
    print(f"choice: {plan['source']} ({plan['kind']})", flush=True)
    if plan.get("validation_candidate"):
        print(f"  validation candidate: {plan['validation_candidate']}")
    for i, m in enumerate(plan["models"], 1):
        extra = f", epoch {m['epoch']}" if m.get("epoch") is not None else ""
        print(f"  model {i}: {m['dir']} fold {m['fold']} {m['checkpoint']} weight {m['weight']:g} "
              f"({m['configuration']}{extra}) sha256 {m['sha256'][:16]}")
    o = plan["overrides"].get("mirror")
    mir = ("on" if plan["mirror"] else "off") + (f" (OVERRIDE: the choice says {'on' if o['choice'] else 'off'})" if o else "")
    print(f"  tile step {plan['step']:g}, mirroring {mir}, fusion {plan['fusion']}")
    print(f"  post-processing: {plan['postprocess_description']} [score-cache key {plan['postprocess_cache_key']}]")
    print(f"  code: {plan['code_source']}", flush=True)


def check_listed(plan: dict, sums: Path) -> None:
    """Report whether each checkpoint's SHA-256 is listed in weights/SHA256SUMS (source checkpoints for packages)."""
    if not sums.is_file():
        print(f"[WARN] {short(sums)} not written yet: checkpoint hashes not compared", flush=True)
        return
    listed = {ln.split()[0] for ln in sums.read_text().splitlines() if ln.strip() and not ln.startswith("#")
              and PH not in ln}
    for i, m in enumerate(plan["models"], 1):
        if m["sha256"] in listed:
            print(f"[ OK ] model {i} checkpoint SHA-256 is listed in {short(sums)}", flush=True)
        else:
            print(f"[WARN] model {i} checkpoint SHA-256 {m['sha256'][:16]} is not listed in {short(sums)}", flush=True)


# --------------------------------------------------------------------------------------------------------- inputs
def cmd_inputs(a) -> None:
    out = Path(a.out).absolute()
    inp, man = out / "input", out / "manifests"
    replace_dir(inp, kit_folder(out) or (inp / "test.csv").is_file())
    replace_dir(man, kit_folder(out) or (man / "raw.csv").is_file())
    (inp / "test_images").mkdir(parents=True)
    man.mkdir(parents=True)
    if a.images:
        folder = Path(a.images).expanduser().absolute()
        pool = [{"id": p.stem, "scroll_id": "", "split": "val", "image": str(p), "label": ""}
                for p in sorted(folder.glob("*.tif"))]
        if not pool:
            die(f"no .tif files in {folder}")
        source = short(folder)
    else:
        m = Path(a.manifest).expanduser().absolute()
        if not m.is_file():
            die(f"manifest not found: {m}")
        rows = read_rows(m)
        if rows and not {"id", "image"} <= set(rows[0]):
            die(f"{m}: needs at least the columns id and image")
        pool = []
        for r in rows:
            if r.get("split", a.split) != a.split:
                continue
            row = {"id": r["id"], "scroll_id": r.get("scroll_id", ""), "split": "val"}
            for k in ("image", "label"):
                v = (r.get(k) or "").strip()
                row[k] = str(Path(v) if Path(v).is_absolute() else m.parent / v) if v else ""
            pool.append(row)
        source = short(m)
    if a.ids:
        by_id = {r["id"]: r for r in pool}
        missing = [i for i in a.ids if i not in by_id]
        if missing:
            die(f"not in {source} (split {a.split}): {' '.join(missing)}")
        chosen = [by_id[i] for i in dict.fromkeys(a.ids)]
    else:
        chosen = pool
    if not chosen:
        die(f"no CTs selected from {source}")
    ids = [r["id"] for r in chosen]
    if len(set(ids)) != len(ids) or not all(SAFE_ID.match(i) for i in ids):
        die("CT ids must be unique and use only letters, digits, '_' and '-'")
    for r in chosen:
        if not Path(r["image"]).is_file():
            die(f"{r['id']}: image not found: {r['image']}")
        if r["label"] and not Path(r["label"]).is_file():
            die(f"{r['id']}: label not found: {r['label']}")
        (inp / "test_images" / f"{r['id']}.tif").symlink_to(Path(r["image"]).absolute())
    write_rows(inp / "test.csv", [{"id": i} for i in ids], ["id"])
    labelled = [r for r in chosen if r["label"]]
    unlabelled = [r for r in chosen if not r["label"]]
    write_rows(man / "raw.csv", labelled, FIELDS)
    write_rows(man / "unlabelled.csv", unlabelled, FIELDS)
    print(f"{len(chosen)} CT(s) from {source}: {len(labelled)} with labels, {len(unlabelled)} without", flush=True)


def selected_ids(out: Path) -> list[str]:
    return [r["id"] for r in read_rows(out / "input" / "test.csv")]


# ---------------------------------------------------------------------------------------------------------- masks
def cmd_masks(a) -> None:
    """Masks from saved float16 probabilities (sheet_predict / fuse_probs output) with the recipe's post-processing,
    written by the notebook's own writer: the scoring path of the validation (tune_postprocess, score_fixed) and the
    deployed path then meet on identical inputs."""
    import numpy as np
    import tifffile
    from nnunet_comparison.kaggle_sheet_inference import write_tiff
    from nnunet_comparison.sheet_postprocess import postprocess
    out = Path(a.out).absolute()
    recipe = read_json(out / "assets" / "recipe.json")
    cfg = post_config(recipe["postprocess"])
    prob_dir = Path(a.prob).expanduser().absolute()
    masks = out / "masks"
    masks.mkdir(parents=True, exist_ok=True)
    log = []
    for cid in selected_ids(out):
        src = prob_dir / f"{cid}.npy"
        if not src.is_file():
            die(f"{cid}: no probabilities at {src}")
        meta = prob_dir / f"{cid}.json"
        info = read_json(meta) if meta.is_file() else {}
        if info and (bool(info.get("mirror")) != bool(recipe["mirror"]) or
                     abs(float(info.get("step", recipe["step"])) - float(recipe["step"])) > 1e-9):
            print(f"WARN {cid}: the probabilities were predicted with mirror={info.get('mirror')} step={info.get('step')}"
                  f", the recipe says mirror={recipe['mirror']} step={recipe['step']}", flush=True)
        tick = time.time()
        with tifffile.TiffFile(out / "input" / "test_images" / f"{cid}.tif") as tif:
            shape = tuple(tif.series[0].shape)
        prob = np.load(src).astype(np.float32)      # as tune_postprocess._score_case reads the cache
        if prob.shape != shape:
            die(f"{cid}: probability shape {prob.shape} != image shape {shape}")
        mask = postprocess(prob, cfg).astype(np.uint8, copy=False)
        write_tiff(masks / f"{cid}.tif", mask)
        sec = round(time.time() - tick, 1)
        log.append({"id": cid, "shape": list(shape), "seconds": sec, "probabilities": short(src),
                    "checkpoint": info.get("checkpoint"), "mirror": info.get("mirror"), "step": info.get("step")})
        print(f"{cid}: mask from saved probabilities in {sec}s", flush=True)
    write_json(masks / "prob_masks.json", log)


# -------------------------------------------------------------------------------------------------- closed labels
def cmd_closed_check(a) -> None:
    """Compare the hole-filled labels made here (tools/make_closed_labels.py) with a shipped set (CLOSED_MANIFEST)."""
    import numpy as np
    import tifffile
    out = Path(a.out).absolute()
    made = {r["id"]: r["label"] for r in read_rows(out / "labels-closed" / "manifest.csv")}
    ids = [r["id"] for r in read_rows(out / "manifests" / "raw.csv")]
    shipped_path = Path(a.shipped).expanduser() if a.shipped else None
    if shipped_path is None or not shipped_path.is_file():
        print(f"hole-filled labels made from the original labels for {len(ids)} CT(s); no shipped set to compare "
              f"({short(shipped_path) if shipped_path else 'CLOSED_MANIFEST unset'})", flush=True)
        return
    shipped = {}
    for r in read_rows(shipped_path):
        lab = Path(r["label"])
        shipped[r["id"]] = lab if lab.is_absolute() else shipped_path.parent / lab
    same, differ, absent = [], [], []
    for cid in ids:
        if cid not in shipped or not shipped[cid].is_file():
            absent.append(cid)
            continue
        x, y = tifffile.imread(made[cid]), tifffile.imread(shipped[cid])
        if x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y):
            same.append(cid)
        else:
            n = int((x != y).sum()) if x.shape == y.shape else -1
            differ.append(f"{cid} ({n} voxels)" if n >= 0 else f"{cid} (shape {x.shape} vs {y.shape})")
    print(f"hole-filled labels: {len(same)} of {len(ids)} identical to {short(shipped_path)}"
          + (f"; not in the shipped set: {' '.join(absent)}" if absent else ""), flush=True)
    if differ:
        print("DIFFERENT hole-filled labels: " + ", ".join(differ), flush=True)
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------- score
def cmd_score(a) -> None:
    """Official v15 scores of a mask folder with the unchanged scrollsurf.evaluate CLI. With --workers N > 1 the CTs are
    split over N scorer processes, each with its own METRIC_DIR (links to the installed venv and vendor folders, its own
    lock; the receipt cache is shared), and the per-volume results are merged."""
    metric = Path(a.metric_dir).expanduser().absolute()
    py = metric / "venv" / "bin" / "python"
    if not py.is_file():
        die(f"official scorer not installed at {metric} (tools/setup_metric.sh; METRIC_DIR in .env)")
    manifest = Path(a.manifest).absolute()
    rows = read_rows(manifest)
    if not rows:
        die(f"no labelled CTs in {manifest}")
    labels = norm_labels(a.labels)
    # only the kit's own subfolder score-work/<labels> is replaced, never the --work folder itself
    work = (Path(a.work).absolute() if a.work else Path(a.output).absolute().parent) / "score-work" / labels
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    workers = max(1, min(a.workers, len(rows)))
    tail = ["--predictions", str(Path(a.masks).absolute()), "--split", "val"] + (["--no-cache"] if a.rescore else [])
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1")
    jobs = []
    if workers == 1:
        chunks = [(metric, manifest, work / "scores.json")]
    else:
        (metric / "score-cache").mkdir(exist_ok=True)
        chunks = []
        for k in range(workers):
            wdir = work / f"metric-{k}"
            (wdir / "tmp").mkdir(parents=True)
            for name in ("venv", "vendor"):
                (wdir / name).symlink_to(metric / name, target_is_directory=True)
            (wdir / "score-cache").symlink_to(metric / "score-cache", target_is_directory=True)
            part = rows[k::workers]
            write_rows(wdir / "manifest.csv", part, FIELDS)
            chunks.append((wdir, wdir / "manifest.csv", wdir / "scores.json"))
    print(f"scoring {len(rows)} CT(s) against the {labels} labels with the official v15 scorer "
          f"({workers} process{'es' if workers > 1 else ''})", flush=True)
    for mdir, man, res in chunks:
        cmd = [str(mdir / "venv" / "bin" / "python"), "-B", "-m", "scrollsurf.evaluate", "--manifest", str(man),
               "--output", str(res)] + tail
        jobs.append((subprocess.Popen(cmd, cwd=REPO, env=dict(env, METRIC_DIR=str(mdir))), res))
    codes = [p.wait() for p, _ in jobs]
    if any(codes):
        die(f"scorer failed (exit codes {codes})", 3)
    parts = [read_json(res) for _, res in jobs]
    keys = ("resources_sha256", "adapter_sha256", "native_extension_sha256")
    if len({tuple(p[k] for k in keys) for p in parts}) != 1:
        die("scorer processes report different scorer builds", 3)
    by_id = {v["id"]: v for p in parts for v in p["per_volume"]}
    per = [by_id[r["id"]] for r in rows]
    merged = {k: parts[0][k] for k in ("evaluator", "resource_version", "resource_url", "resources_sha256", "parameters",
                                       "adapter_sha256", "native_extension_sha256", "topology_tiling", "split")}
    merged.update({"labels": labels, "manifest": short(manifest), "masks": short(Path(a.masks)), "workers": workers,
                   "number_of_volumes": len(per), "per_volume": per,
                   "means": {k: sum(v[k] for v in per) / len(per) for k in METRICS},
                   "official_outputs": [short(res) for _, res in jobs]})
    write_json(a.output, merged)
    m = merged["means"]
    print(f"{labels}: mean v15 {m['composite']:.6f} (topo {m['toposcore']:.4f}, sdice {m['surface_dice']:.4f}, "
          f"voi {m['voi_score']:.4f}) over {len(per)} CT(s)", flush=True)


# --------------------------------------------------------------------------------------------------------- report
def read_expected(path: Path | None):
    """(rows by (id, labels), metadata, number of placeholder rows) from an expected-score CSV ('#' lines = metadata)."""
    if path is None or not path.is_file():
        return {}, {}, 0
    meta, lines = {}, []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("#"):
            k, sep, v = ln[1:].strip().partition(":")
            if sep and k.strip() in ("recipe", "scores", "source", "tolerance"):
                meta[k.strip()] = v.strip()
        elif ln.strip():
            lines.append(ln)
    rows, placeholders = {}, 0
    for r in csv.DictReader(lines):
        if any(PH in (v or "") for v in r.values()):
            placeholders += 1
            continue
        try:
            rows[(r["id"], norm_labels(r["labels"]))] = {k: float(r[k]) for k in METRICS if r.get(k) not in (None, "")}
        except (KeyError, ValueError) as e:
            die(f"{path}: bad row {r} ({e})")
    if "recipe" in meta:
        try:
            meta["recipe"] = json.loads(meta["recipe"])
        except ValueError:
            die(f"{path}: the '# recipe:' line is not JSON")
    return rows, meta, placeholders


def recipe_differences(expected: dict, run: dict) -> list[str]:
    diffs = []
    for k in ("models", "step", "mirror", "fusion", "postprocess"):
        if expected.get(k) != run.get(k):
            diffs.append(k)
    return diffs


def cmd_report(a) -> None:
    out = Path(a.out).absolute()
    plan = read_json(out / "plan.json") if (out / "plan.json").is_file() else {}
    scores = {lab: read_json(out / f"scores_{lab}.json") for lab in LABELS if (out / f"scores_{lab}.json").is_file()}
    exp_path = Path(a.expected).expanduser() if a.expected else None
    expected, meta, placeholders = read_expected(exp_path)
    tol = float(a.tol)
    if not scores:
        print("no scores to report (no labelled CTs, or scoring skipped)", flush=True)
        write_json(out / "summary.json", {"verdict": "NOT SCORED", "plan": plan.get("fingerprint")})
        return
    # comparability of the expected scores with this run
    note, binding = "", True
    if not expected:
        verdict_base = "NOT CHECKED"
        note = (f"{short(exp_path)} holds no expected scores yet" + (f" ({placeholders} placeholder rows)" if placeholders
                else "") if exp_path and exp_path.is_file() else f"no expected-score file ({a.expected})")
    else:
        verdict_base = None
        if "recipe" in meta and plan:
            diffs = recipe_differences(meta["recipe"], plan["fingerprint"])
            if diffs:
                if set(diffs) <= set(plan.get("overrides", {})):
                    binding = False
                    note = (f"this run overrides {', '.join(diffs)}; the expected scores belong to the configuration as "
                            "chosen, so the comparison is shown for information only")
                else:
                    note = (f"the expected scores belong to a different configuration (differs in: {', '.join(diffs)}); "
                            "check the weights and the choice file")
                    verdict_base = "FAIL"
        elif "recipe" not in meta:
            note = "the expected-score file records no configuration; compared by volume id only"
    rows_out, table, n_cmp, n_bad = [], [], 0, 0
    ids = []
    for lab in LABELS:
        for v in scores.get(lab, {}).get("per_volume", []):
            if v["id"] not in ids:
                ids.append(v["id"])
    per_lab = {lab: {v["id"]: v for v in scores[lab]["per_volume"]} for lab in scores}
    for cid in ids:
        line = {"id": cid, "scroll_id": next((per_lab[l][cid].get("scroll_id", "") for l in per_lab if cid in per_lab[l]), "")}
        for lab in LABELS:
            v = per_lab.get(lab, {}).get(cid)
            if v is None:
                continue
            e = expected.get((cid, lab))
            delta = None if e is None or "composite" not in e else v["composite"] - e["composite"]
            status = "-" if delta is None else ("OK" if abs(delta) <= tol else "DIFF")
            if delta is not None:
                n_cmp += 1
                n_bad += status == "DIFF"
            line[lab] = (v, e, delta, status)
            row = {"id": cid, "scroll_id": v.get("scroll_id", ""), "labels": lab,
                   **{k: v[k] for k in METRICS}, "voi_split": v.get("voi_split"), "voi_merge": v.get("voi_merge")}
            for d, w in COUNTS:
                row[f"b{d}_{w}"] = v.get("topology_by_dimension", {}).get(d, {}).get(w, "")
            row.update({"expected_composite": "" if e is None else e.get("composite", ""),
                        "delta": "" if delta is None else f"{delta:+.6f}", "status": status,
                        "elapsed_seconds": v.get("elapsed_seconds", ""), "cache_hit": v.get("cache_hit", "")})
            rows_out.append(row)
        table.append(line)
    count_fields = [f"b{d}_{w}" for d, w in COUNTS]
    fields = ["id", "scroll_id", "labels", *METRICS, "voi_split", "voi_merge", *count_fields, "expected_composite",
              "delta", "status", "elapsed_seconds", "cache_hit"]
    write_rows(out / "scores.csv", rows_out, fields)
    for lab in scores:   # the score CSVs tools/render_review.py --scores reads (with the label version it checks)
        write_rows(out / f"panel_scores_{lab}.csv", [r for r in rows_out if r["labels"] == lab],
                   ["id", "scroll_id", "labels", *METRICS, "voi_split", "voi_merge", *count_fields])

    if verdict_base:
        verdict = verdict_base
    elif n_cmp == 0:
        verdict = "NOT CHECKED"
        note = note or "no expected scores for these CTs"
    elif not binding:
        verdict = "INFORMATIONAL"
    else:
        verdict = "PASS" if n_bad == 0 else "FAIL"

    def f(x, nd=6):
        return "" if x is None else f"{x:.{nd}f}"

    labs = [l for l in LABELS if l in scores]
    head = f"{'id':<12} {'scroll':>6}"
    for lab in labs:
        head += f" | {lab + ' v15':>17} {'expected':>9} {'delta':>10} {'':>4}"
    head += f" | {'topo':>5} {'sdice':>5} {'voi':>5}"
    lines = [head, "-" * len(head)]
    md = ["| id | scroll | " + " | ".join(f"{l} v15 | expected | delta | status" for l in labs)
          + f" | TopoScore ({labs[0]}) | SurfaceDice | VOI |",
          "|---|---|" + "---:|---:|---:|---|" * len(labs) + "---:|---:|---:|"]
    for line in table:
        s = f"{line['id']:<12} {line['scroll_id']:>6}"
        m = f"| {line['id']} | {line['scroll_id']} |"
        for lab in labs:
            v, e, d, st = line.get(lab, (None, None, None, ""))
            s += (f" | {f(v['composite'] if v else None):>17} {f(e.get('composite') if e else None):>9} "
                  f"{'' if d is None else f'{d:+.6f}':>10} {st:>4}")
            m += (f" {f(v['composite'] if v else None)} | {f(e.get('composite') if e else None)} | "
                  f"{'' if d is None else f'{d:+.6f}'} | {st} |")
        primary = next((line[l][0] for l in labs if l in line), None)
        s += f" | {primary['toposcore']:.3f} {primary['surface_dice']:.3f} {primary['voi_score']:.3f}"
        m += f" {primary['toposcore']:.3f} | {primary['surface_dice']:.3f} | {primary['voi_score']:.3f} |"
        lines.append(s)
        md.append(m)
    lines.append("-" * len(head))
    s = f"{'mean':<12} {'':>6}"
    m = "| **mean** | |"
    for lab in labs:
        vals = [line[lab][0]["composite"] for line in table if lab in line]
        evs = [line[lab][1]["composite"] for line in table if lab in line and line[lab][1] and "composite" in line[lab][1]]
        mean_v = sum(vals) / len(vals)
        mean_e = sum(evs) / len(evs) if len(evs) == len(vals) else None
        d = None if mean_e is None else mean_v - mean_e
        s += f" | {mean_v:>17.6f} {f(mean_e):>9} {'' if d is None else f'{d:+.6f}':>10} {'':>4}"
        m += f" {mean_v:.6f} | {f(mean_e)} | {'' if d is None else f'{d:+.6f}'} | |"
    prim = scores[labs[0]]["means"]
    s += f" | {prim['toposcore']:.3f} {prim['surface_dice']:.3f} {prim['voi_score']:.3f}"
    m += f" {prim['toposcore']:.3f} | {prim['surface_dice']:.3f} | {prim['voi_score']:.3f} |"
    lines.append(s)
    md.append(m)

    print(f"\nOfficial v15 per volume (TopoScore / SurfaceDice / VOI on the {labs[0]} labels); expected: "
          f"{short(exp_path) if exp_path else '-'}", flush=True)
    print("\n".join(lines))
    tol_text = f"tolerance |delta v15| <= {tol:g} per volume and label version"
    if verdict == "PASS":
        msg = f"PASS: {n_cmp} of {n_cmp} comparisons within the {tol_text}"
    elif verdict == "FAIL" and n_bad:
        msg = f"FAIL: {n_bad} of {n_cmp} comparisons outside the {tol_text}"
    else:
        msg = verdict
    if note:
        msg += f" ({note})"
    print(msg, flush=True)
    for line in table:            # where a DIFF comes from: one topology change, or a shift of every term
        for lab in labs:
            v, e, d, st = line.get(lab, (None, None, None, ""))
            if st == "DIFF":
                parts = ", ".join(f"{k} {v[k] - e[k]:+.6f}" for k in METRICS[1:] if k in e)
                counts = "/".join(f"{v.get('topology_by_dimension', {}).get(dim, {}).get('predicted', '?')}"
                                  for dim in ("0", "1", "2"))
                print(f"  {line['id']} {lab}: v15 {d:+.6f}; {parts}; predicted Betti counts b0/b1/b2 {counts}",
                      flush=True)
    missing = [line["id"] for line in table if not any(lab in line and line[lab][1] for lab in labs)]
    if expected and missing:
        print(f"no expected scores for: {' '.join(missing)}", flush=True)

    timing = {}
    tpath = out / "timing.tsv"
    if tpath.is_file():
        for ln in tpath.read_text().splitlines():
            k, _, v = ln.partition("\t")
            timing[k] = float(v)
    summary = {"verdict": verdict, "note": note, "tolerance": tol, "comparisons": n_cmp, "outside_tolerance": n_bad,
               "volumes": len(table), "means": {lab: scores[lab]["means"] for lab in scores},
               "expected": short(exp_path) if exp_path else None, "plan": plan.get("fingerprint"),
               "overrides": plan.get("overrides", {}), "timing_seconds": timing}
    write_json(out / "summary.json", summary)
    env = plan.get("environment", {})
    o = plan.get("overrides", {}).get("mirror")
    rep = [f"# test_model report", "",
           f"- created: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}",
           f"- choice: `{plan.get('source', '?')}` ({plan.get('kind', '?')}), code from the {plan.get('code_source', '?')}",
           *[f"- model {i}: `{mm['dir']}` fold {mm['fold']} `{mm['checkpoint']}` weight {mm['weight']:g}, "
             f"SHA-256 `{mm['sha256'][:16]}`" for i, mm in enumerate(plan.get("models", []), 1)],
           f"- tile step {plan.get('step')}, mirroring {'on' if plan.get('mirror') else 'off'}"
           + (f" (override; the choice says {'on' if o['choice'] else 'off'})" if o else "")
           + f", fusion {plan.get('fusion')}",
           f"- post-processing: {plan.get('postprocess_description', '?')} (score-cache key "
           f"`{plan.get('postprocess_cache_key', '?')}`)",
           f"- environment: " + ", ".join(f"{k} {v}" for k, v in env.items()),
           f"- scorer: official v15 (`scrollsurf.evaluate`), resources SHA-256 "
           f"`{scores[labs[0]]['resources_sha256'][:16]}`", "", *md, "", f"**{msg}**", ""]
    if timing:
        rep.append("Time per stage (s): " + ", ".join(f"{k} {v:.0f}" for k, v in timing.items()))
    (out / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    if verdict == "FAIL":
        raise SystemExit(1)


# ------------------------------------------------------------------------------------------------------- expected
def cmd_expected(a) -> None:
    """Expected-score CSV for test_model.sh from the scores the validation reported: a tuner / score_fixed output folder
    (<dir>/cache/<id>_<key>.json, key = the plan's post-processing) or a scores JSON (scrollsurf.evaluate or
    testkit score output), one --entry per label version."""
    plan = read_json(a.plan)
    key = plan["postprocess_cache_key"]
    want = None
    if a.manifest:
        want = [r["id"] for r in read_rows(Path(a.manifest)) if r.get("split", "val") == "val"]
    if a.ids:
        want = list(a.ids)
    scroll = {}
    if a.manifest:
        scroll = {r["id"]: r.get("scroll_id", "") for r in read_rows(Path(a.manifest))}
    rows, sources = [], []
    for spec in a.entry:
        lab, _, src = spec.partition(":")
        lab, p = norm_labels(lab), Path(src).expanduser()
        if p.is_file():
            d = read_json(p)
            got = {v["id"]: v for v in d["per_volume"]}
            sources.append(f"{lab}: scores file {p.name}")
        else:
            cache = p / "cache" if (p / "cache").is_dir() else p
            got = {f.name.rsplit("_", 1)[0]: read_json(f) for f in sorted(cache.glob(f"*_{key}.json"))}
            if not got:
                die(f"no cached scores with key {key} in {cache}")
            sources.append(f"{lab}: score cache {short(cache)} (key {key})")
        ids = want if want is not None else sorted(got)
        missing = [i for i in ids if i not in got]
        if missing:
            die(f"{lab}: no score for {' '.join(missing)} in {src}")
        for cid in ids:
            v = got[cid]
            rows.append({"id": cid, "scroll_id": v.get("scroll_id") or scroll.get(cid, ""), "labels": lab,
                         **{k: repr(float(v[k])) for k in METRICS}})      # full precision: identical scores give 0
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        fh.write("# Expected per-volume official v15 scores for scripts/test_model.sh (written by scripts/testkit.py "
                 "expected).\n")
        if a.note:
            fh.write(f"# scores: {a.note}\n")
        fh.write(f"# source: {'; '.join(sources)}\n")
        fh.write(f"# recipe: {json.dumps(plan['fingerprint'], sort_keys=True)}\n")
        w = csv.DictWriter(fh, fieldnames=["id", "scroll_id", "labels", *METRICS], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}", flush=True)


# ----------------------------------------------------------------------------------------------------------- sums
def cmd_sums(a) -> None:
    c = Checks()
    f = Path(a.file).expanduser()
    base = Path(a.base).expanduser() if a.base else f.parent
    if not f.is_file():
        tmpl = f.with_name(f.name + ".template")
        c.warn(f"{short(f)} not written yet" + (f" (only {tmpl.name}; filled in after the final choice)"
                                                 if tmpl.is_file() else "") + ": no weight checksums verified")
        c.done()
    n = {"ok": 0, "missing": 0, "bad": 0, "placeholder": 0}
    for ln in f.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if PH in ln:
            n["placeholder"] += 1
            continue
        h, _, rel = ln.partition(" ")
        rel = rel.strip().lstrip("*")
        p = base / rel
        if not p.is_file():
            n["missing"] += 1
            c.warn(f"weights: {rel} missing under {short(base)}")
        elif sha256(p) != h.lower():
            n["bad"] += 1
            c.bad(f"weights: {rel} SHA-256 differs from {f.name}")
        else:
            n["ok"] += 1
            c.ok(f"weights: {rel} SHA-256 matches")
    msg = f"{f.name}: {n['ok']} match, {n['bad']} differ, {n['missing']} missing"
    if n["placeholder"]:
        msg += f", {n['placeholder']} placeholder lines"
    (c.bad if n["bad"] else c.warn if n["missing"] or n["placeholder"] else c.ok)(msg)
    c.done()


# --------------------------------------------------------------------------------------------------- environments
def pinned(req: Path) -> dict:
    out = {}
    if req.is_file():
        for ln in req.read_text().splitlines():
            ln = ln.split("#", 1)[0].strip()
            if "==" in ln:
                k, v = ln.split("==", 1)
                out[k.strip().lower().replace("_", "-")] = v.strip()
    return out


def compare_pins(c: Checks, req: Path, what: str) -> None:
    from importlib.metadata import PackageNotFoundError, version
    pins = pinned(req)
    if not pins:
        c.warn(f"{short(req)} not found: package versions not compared")
        return
    differ, absent = [], []
    for name, want in pins.items():
        try:
            have = version(name)
        except PackageNotFoundError:
            absent.append(name)
            continue
        if have != want:
            differ.append(f"{name} {have} (pinned {want})")
    if differ or absent:
        c.warn(f"{what}: {len(pins) - len(differ) - len(absent)} of {len(pins)} pinned packages match {short(req)}; "
               + (f"different: {', '.join(differ[:8])}" if differ else "")
               + (f"; not installed: {', '.join(absent[:8])}" if absent else ""))
    else:
        c.ok(f"{what}: all {len(pins)} pinned packages match {short(req)}")


def cmd_env(a) -> None:
    """Training / inference environment: Python, torch, CUDA, nnU-Net, the trainer registration, panel libraries."""
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    c = Checks()
    c.ok(f"inference python {platform.python_version()} ({short(sys.executable)})")
    try:
        import torch
        cuda = torch.version.cuda or "none"
        cudnn = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        c.ok(f"torch {torch.__version__} (CUDA build {cuda}, cuDNN {cudnn})")
        if torch.cuda.is_available():
            for k in range(torch.cuda.device_count()):
                free, total = torch.cuda.mem_get_info(k)
                c.ok(f"GPU {k}: {torch.cuda.get_device_name(k)}, {total / 2**30:.1f} GiB, {free / 2**30:.1f} GiB free")
        else:
            c.warn("no CUDA GPU visible: test_model.sh needs a GPU for inference (or --prob with saved probabilities)")
    except ImportError as e:
        c.bad(f"torch not importable ({e}); see requirements.txt")
    try:
        from importlib.metadata import version
        nv = version("nnunetv2")
        (c.ok if nv == "2.8.1" else c.warn)(f"nnunetv2 {nv}" + ("" if nv == "2.8.1" else " (the runs used 2.8.1)"))
        import nnunetv2
        from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
        found = recursive_find_python_class(os.path.join(nnunetv2.__path__[0], "training", "nnUNetTrainer"),
                                            "nnUNetTrainerSheetSSL", "nnunetv2.training.nnUNetTrainer")
        if found is not None:
            c.ok("nnU-Net finds the trainer nnUNetTrainerSheetSSL (needed for the original checkpoints)")
        else:
            c.warn("nnU-Net does not find nnUNetTrainerSheetSSL: train/install_shim.sh registers it (needed for the "
                   "original checkpoints of a final_choice.json; package checkpoints load without it)")
    except Exception as e:  # noqa: BLE001
        c.bad(f"nnU-Net not usable ({type(e).__name__}: {e})")
    from importlib.metadata import PackageNotFoundError, version as dist_version
    for mod, dist, why in (("numpy", "numpy", "arrays"), ("scipy", "scipy", "post-processing"),
                           ("tifffile", "tifffile", "TIFF masks"),
                           ("cc3d", "connected-components-3d", "post-processing steps and panels"),
                           ("matplotlib", "matplotlib", "panels")):
        try:
            __import__(mod)
            try:
                v = dist_version(dist)
            except PackageNotFoundError:
                v = "?"
            c.ok(f"{dist} {v} ({why})")
        except ImportError:
            (c.warn if why == "panels" else c.bad)(f"{dist} missing ({why})")
    compare_pins(c, REPO / "requirements.txt", "inference environment")
    c.done()


def cmd_metric(a) -> None:
    """Official scorer environment (run with METRIC_DIR/venv/bin/python): the same pinned-resource checks
    scrollsurf.evaluate makes before scoring, plus a 64^3 smoke test."""
    c = Checks()
    from scrollsurf import evaluate as ev
    c.ok(f"scorer python {platform.python_version()} ({short(sys.executable)}), METRIC_DIR {short(ev.METRIC_DIR)}")
    try:
        sums = ev.METRIC_DIR / "vendor" / "SHA256SUMS"
        pinned_text = (REPO / "tools" / "setup_metric_v15.sha256").read_text(encoding="utf-8")
        if hashlib.sha256(pinned_text.encode()).hexdigest() == sha256(sums):
            c.ok("scorer resources match the pinned v15 manifest (tools/setup_metric_v15.sha256)")
        else:
            c.bad("scorer resources differ from the pinned v15 manifest: rerun tools/setup_metric.sh")
        from topometrics import leaderboard
        installed = Path(leaderboard.__file__).resolve().parent
        changed = []
        for line in pinned_text.splitlines():
            h, name = line.split("  ", 1)
            if name.startswith("topological-metrics-kaggle/src/topometrics/") and name.endswith(".py"):
                if sha256(installed / Path(name).name) != h:
                    changed.append(Path(name).name)
        (c.bad if changed else c.ok)(f"official metric sources {'changed: ' + ', '.join(changed) if changed else 'unchanged'}")
        from topometrics._bm_loader import load_betti_matching
        native = load_betti_matching().__file__
        c.ok(f"Betti-matching extension loads ({Path(native).name})")
        import numpy as np
        lab = np.zeros((64, 64, 64), np.uint8)
        lab[:, 20:23, :] = 1
        lab[:, 40:43, 8:56] = 1
        s = ev.score_volume(lab.copy(), lab)
        (c.ok if abs(s["composite"] - 1.0) < 1e-9 else c.bad)(
            f"scorer smoke test (prediction = label, 64^3): v15 {s['composite']:.6f}")
    except Exception as e:  # noqa: BLE001
        c.bad(f"official scorer not usable ({type(e).__name__}: {e}); run tools/setup_metric.sh")
    compare_pins(c, REPO / "requirements-metric.txt", "scorer environment")
    c.done()


def cmd_data(a) -> None:
    """Validation data: the manifest, its files, and agreement with configs/splits/split.csv."""
    c = Checks()
    m = Path(a.manifest).expanduser()
    if not m.is_file():
        c.bad(f"validation manifest not found: {m} (tools/prepare_data.py writes it; VAL_MANIFEST in .env)")
        c.done()
    rows = [r for r in read_rows(m) if r.get("split") == "val"]
    miss = []
    for r in rows:
        for k in ("image", "label"):
            p = Path(r[k]) if Path(r[k]).is_absolute() else m.parent / r[k]
            if not p.is_file():
                miss.append(f"{r['id']} {k}")
    (c.bad if miss else c.ok)(f"{short(m)}: {len(rows)} validation CTs" +
                              (f"; missing files: {', '.join(miss[:6])}" if miss else ", all images and labels present"))
    split = REPO / "configs" / "splits" / "split.csv"
    if split.is_file():
        roles = {r["id"]: r["role"] for r in read_rows(split)}
        val = {i for i, role in roles.items() if role in ("val_53997", "val_44430")}
        ids = {r["id"] for r in rows}
        if ids == val:
            c.ok(f"the manifest holds exactly the {len(val)} validation CTs of configs/splits/split.csv")
        else:
            extra = sorted(ids - val)
            msg = f"manifest vs configs/splits/split.csv: {len(ids & val)} of {len(val)} validation CTs present"
            if extra:
                msg += f"; CTs that are not validation CTs: {' '.join(extra[:6])}"
            c.warn(msg)
    closed = Path(a.closed).expanduser() if a.closed else None
    if closed and closed.is_file():
        n = len([r for r in read_rows(closed) if r.get("split") == "val"])
        c.ok(f"hole-filled labels {short(closed)}: {n} CTs (test_model.sh remakes them and compares)")
    else:
        c.ok("no shipped hole-filled labels (CLOSED_MANIFEST); test_model.sh makes them with tools/make_closed_labels.py")
    c.done()


# ------------------------------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    work = os.environ.get("WORK_DIR", str(Path.home() / "vesuvius-work"))
    p = sub.add_parser("plan")
    p.add_argument("--choice", required=True)
    p.add_argument("--out")
    p.add_argument("--mirror", choices=("keep", "on", "off"), default="keep")
    p.add_argument("--weights", default=os.environ.get("WEIGHTS_DIR", str(REPO / "weights")))
    p.add_argument("--work", default=work)
    p.add_argument("--dry-run", action="store_true", help="resolve and check only; write nothing")
    p.add_argument("--sums", help="also report whether the checkpoint hashes are listed in this SHA256SUMS file")
    p = sub.add_parser("inputs")
    p.add_argument("--out", required=True)
    p.add_argument("--manifest")
    p.add_argument("--images")
    p.add_argument("--split", default="val")
    p.add_argument("ids", nargs="*")
    p = sub.add_parser("masks")
    p.add_argument("--out", required=True)
    p.add_argument("--prob", required=True)
    p = sub.add_parser("closed-check")
    p.add_argument("--out", required=True)
    p.add_argument("--shipped")
    p = sub.add_parser("score")
    p.add_argument("--manifest", required=True)
    p.add_argument("--masks", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--metric-dir", default=os.environ.get("METRIC_DIR", str(REPO / "work" / "metric")))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--work", help="parent of the scorer's scratch folder score-work/<labels> (default: next to --output)")
    p.add_argument("--rescore", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    p.add_argument("--expected", default=str(REPO / "configs" / "expected_scores.csv"))
    p.add_argument("--tol", type=float, default=0.001)
    p = sub.add_parser("expected")
    p.add_argument("--plan", required=True)
    p.add_argument("--entry", action="append", required=True, help="LABELS:SOURCE (raw, hole-filled or sheet-wise)")
    p.add_argument("--output", required=True)
    p.add_argument("--manifest")
    p.add_argument("--ids", nargs="*")
    p.add_argument("--note", default="")
    p = sub.add_parser("sums")
    p.add_argument("--file", default=str(REPO / "weights" / "SHA256SUMS"))
    p.add_argument("--base")
    sub.add_parser("env")
    sub.add_parser("metric")
    p = sub.add_parser("data")
    p.add_argument("--manifest", default=os.environ.get("VAL_MANIFEST", f"{work}/data/val_all/manifest.csv"))
    p.add_argument("--closed", default=os.environ.get("CLOSED_MANIFEST", f"{work}/data/val_closed/manifest.csv"))
    a = ap.parse_args()
    {"plan": cmd_plan, "inputs": cmd_inputs, "masks": cmd_masks, "closed-check": cmd_closed_check, "score": cmd_score,
     "report": cmd_report, "expected": cmd_expected, "sums": cmd_sums, "env": cmd_env, "metric": cmd_metric,
     "data": cmd_data}[a.cmd](a)


if __name__ == "__main__":
    # exit status: 0 = done or a positive check; 1 = a negative check (FAIL, different labels, checksum mismatch);
    # 2 = usage or setup error; 3 = a step failed unexpectedly (traceback above)
    try:
        main()
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        raise SystemExit(3)
