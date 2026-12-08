"""Package the self-trained sheet model(s) as one private Kaggle input plus an offline notebook.

    # build (run with the training venv: needs torch)
    python tools/stage_private_sheet.py build --out artifacts/kaggle-sheet-v1 \
        --model RESULTS/.../nnUNetTrainerSheetSSL__SheetPlans__3d_fullres:1:checkpoint_final.pth:1.0 \
        --postprocess post/frozen.json [--mirror] [--step 0.5]
    # bind to a Kaggle account (writes dataset-metadata.json and kernel-metadata.json)
    python tools/stage_private_sheet.py bind --out artifacts/kaggle-sheet-v1 --owner SLUG
    # local offline replay of the exact notebook cell on a fake competition folder
    python tools/stage_private_sheet.py replay --out artifacts/kaggle-sheet-v1 --input DIR --output DIR

Checkpoints are slimmed to their network weights and relabelled as the stock nnUNetTrainer, which
builds the identical network from plans.json. Trainers that change only the loss or the augmentation (SSL, Gap,
Squeeze) are relabelled as they are; the geometry-head trainers (Geo, GeoFast, GeoScratch) train a wrapper around
the stock network whose output layers carry auxiliary channels after the two segmentation channels, and their
weights are converted to the stock network: the wrapper prefix is removed and each output layer keeps the
segmentation channels, the only ones the wrapper returns at inference, so the predictions are unchanged.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
# Offline wheels bundled into every package (receipt: kaggle/wheelhouse/nnunet-wheelhouse.json); SHEET_WHEELHOUSE
# (see env.example) overrides the default folder.
WHEELS = Path(os.environ.get("SHEET_WHEELHOUSE") or ROOT / "artifacts/kaggle-v174-cp313-projected-wheels")
MARKER, ARCHIVE = "vesuvius-sheet-assets.json", "vesuvius-sheet-assets.zip"
NOTEBOOK = "papyrus-surface-detection.ipynb"
COMPETITION = "vesuvius-challenge-surface-detection"
DATA_SLUG, KERNEL_SLUG = "papyrus-surface-inputs", "papyrus-surface-detection"
SAME_NETWORK = {"nnUNetTrainer", "nnUNetTrainerSheetBase", "nnUNetTrainerSheetSSL", "nnUNetTrainerSheetGap",
                "nnUNetTrainerSheetSqueeze"}
AUX_HEADS = {"nnUNetTrainerSheetGeo", "nnUNetTrainerSheetGeoFast", "nnUNetTrainerSheetGeoScratch"}
N_SEG = 2  # segmentation outputs (background, sheet); geometry trainers append their auxiliary channels
CODE = ["nnunet_comparison/__init__.py", "nnunet_comparison/sheet_postprocess.py",
        "nnunet_comparison/topo_repair.py", "nnunet_comparison/topo_proxy.py", "nnunet_comparison/plug_lut.py",
        "nnunet_comparison/kaggle_sheet_inference.py"]
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:151618ddd491958a87b4badd21e5e9fb646f408ad4582dcdde1c331f53864d71"


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encoded(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def member(name):
    info = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
    info.create_system, info.external_attr, info.compress_type = 3, 0o100644 << 16, ZIP_STORED
    return info


NOTEBOOK_CELL = r'''import hashlib, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

started = time.monotonic()
inputs = Path(os.environ.get('SCROLL_INPUT', '/kaggle/input'))
work = Path(os.environ.get('SCROLL_OUTPUT', '/kaggle/working'))
MARKER, ARCHIVE = 'vesuvius-sheet-assets.json', 'vesuvius-sheet-assets.zip'
EXPECTED_MARKER, EXPECTED_ARCHIVE = '__MARKER_SHA__', '__ARCHIVE_SHA__'


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def exactly_one(items, what):
    found = list(items)
    if len(found) != 1:
        raise ValueError(f'Expected exactly one {what}, found {len(found)}')
    return found[0]


def resolve_assets(scratch):
    markers = [m for m in inputs.rglob(MARKER) if sha256(m) == EXPECTED_MARKER]
    if markers:
        root = exactly_one(markers, 'asset inventory').parent
    else:
        archive = exactly_one((a for a in inputs.rglob(ARCHIVE) if sha256(a) == EXPECTED_ARCHIVE), 'asset ZIP')
        root = Path(scratch) / 'assets'
        root.mkdir()
        with ZipFile(archive) as package:
            for info in package.infolist():
                name = PurePosixPath(info.filename)
                if name.is_absolute() or '..' in name.parts or info.is_dir():
                    raise ValueError(f'Unexpected asset member {info.filename!r}')
                target = root.joinpath(*name.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with package.open(info) as src, target.open('xb') as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
        if sha256(root / MARKER) != EXPECTED_MARKER:
            raise ValueError('Asset inventory changed')
    inventory = json.loads((root / MARKER).read_text(encoding='utf-8'))
    for name, entry in inventory['members'].items():
        path = root / name
        if not path.is_file() or path.stat().st_size != entry['bytes'] or sha256(path) != entry['sha256']:
            raise ValueError(f'Incomplete or changed asset {name}')
    return root


manifest = exactly_one((p for p in inputs.rglob('test.csv') if (p.parent / 'test_images').is_dir()),
                       'competition test.csv')
work.mkdir(parents=True, exist_ok=True)
scratch = Path('/kaggle/temp') if Path('/kaggle/temp').is_dir() else work
with tempfile.TemporaryDirectory(dir=scratch, prefix='sheet-inputs-') as extracted:
    assets = resolve_assets(extracted)
    minutes = 535 - (time.monotonic() - started) / 60
    command = [sys.executable, '-B', str(assets / 'code/launch_sheet.py'), '--assets', str(assets),
               '--manifest', str(manifest), '--out', str(work), '--minutes', f'{minutes:.1f}']
    if os.environ.get('SHEET_REPLAY_NO_INSTALL') == '1':
        command.append('--no-install')
    subprocess.run(command, check=True)
for leftover in ('offline-venv', 'tmp', 'cache', 'masks'):
    shutil.rmtree(work / leftover, ignore_errors=True)
print(json.dumps(json.loads((work / 'inference.json').read_text())['cases']), 'cases written to submission.zip')
'''


def notebook(marker_sha, archive_sha, credit=None):
    """credit: None for a package of self-trained models only; otherwise the sentence that credits the public
    checkpoint(s) fused with them (shown in the notebook's introduction)."""
    code = NOTEBOOK_CELL.replace("__MARKER_SHA__", marker_sha).replace("__ARCHIVE_SHA__", archive_sha)
    compile(code, NOTEBOOK, "exec")
    if credit:
        intro = ("# Papyrus sheet surface detection (self-trained nnU-Net ResEnc-L fused with a credited public "
                 "checkpoint)\n",
                 "Attach the Vesuvius Surface Detection competition and the private input dataset. The notebook "
                 "verifies the bundled weights, code and Linux wheels, predicts each hidden CT with the fused "
                 "models, applies the frozen post-processing chosen on grouped validation and writes "
                 "`/kaggle/working/submission.zip`. GPU on, internet off.\n\n",
                 f"{credit} Our models were trained from an SSL-pretrained (OpenMind MAE) ResEnc-L initialisation "
                 "on the public training scrolls.\n")
    else:
        intro = ("# Papyrus sheet surface detection (self-trained nnU-Net ResEnc-L)\n",
                 "Attach the Vesuvius Surface Detection competition and the private input dataset. The notebook "
                 "verifies the bundled weights, code and Linux wheels, predicts each hidden CT with the "
                 "self-trained model, applies the frozen post-processing chosen on grouped validation and "
                 "writes `/kaggle/working/submission.zip`. GPU on, internet off.\n\n",
                 "Model trained from an SSL-pretrained (OpenMind MAE) ResEnc-L initialisation on the public "
                 "training scrolls.\n")
    return {"cells": [{"cell_type": "markdown", "metadata": {}, "source": list(intro)},
                      {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                       "source": code.splitlines(keepends=True)}],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def strip_aux_heads(weights: dict) -> dict:
    """Stock-network weights from a geometry-head checkpoint (see the module docstring)."""
    out, sliced = {}, 0
    for k, v in weights.items():
        if not k.startswith("net."):
            raise ValueError(f"unexpected tensor {k} in a geometry-head checkpoint (expected the 'net.' wrapper prefix)")
        k = k[len("net."):]
        if re.search(r"(^|\.)seg_layers\.\d+\.(weight|bias)$", k):
            if v.shape[0] <= N_SEG:
                raise ValueError(f"{k} has {v.shape[0]} output channels; expected segmentation plus auxiliary ones")
            v, sliced = v[:N_SEG].clone(), sliced + 1
        out[k] = v
    if not sliced:
        raise ValueError("no output layer found in the geometry-head checkpoint")
    return out


def slim_checkpoint(src: Path, dst: Path):
    import torch
    ck = torch.load(src, map_location="cpu", weights_only=False)
    weights = ck["network_weights"]
    if ck["trainer_name"] in AUX_HEADS:
        weights = strip_aux_heads(weights)
    elif ck["trainer_name"] not in SAME_NETWORK and not re.fullmatch(r"nnUNetTrainer_\d+epochs", ck["trainer_name"]):
        raise ValueError(f"{src}: trainer {ck['trainer_name']} changes the network; not supported")
    slim = {"network_weights": weights, "trainer_name": "nnUNetTrainer",
            "init_args": {"configuration": ck["init_args"]["configuration"]},
            "inference_allowed_mirroring_axes": ck.get("inference_allowed_mirroring_axes"),
            "current_epoch": ck.get("current_epoch")}
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, dst)
    return ck["trainer_name"], ck["init_args"]["configuration"], ck.get("current_epoch")


def build(args):
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new staging folder: {out}")
    cfg = json.loads(args.postprocess.read_text(encoding="utf-8"))
    sys.path.insert(0, str(ROOT))
    from nnunet_comparison.sheet_postprocess import PostConfig
    unknown = sorted(set(cfg) - set(PostConfig.__dataclass_fields__))
    if unknown:  # from_dict would drop them silently and ship a different post-processing
        raise SystemExit(f"unknown post-processing keys in {args.postprocess}: {unknown}")
    PostConfig.from_dict(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        temp = Path(temp)
        files, models = {}, []
        for i, spec in enumerate(args.model, 1):
            folder, fold, ckpt, weight = spec.rsplit(":", 3)
            folder = Path(folder)
            name = f"weights/model_{i}"
            slim = temp / name / f"fold_{fold}" / "checkpoint.pth"
            trainer, config, epoch = slim_checkpoint(folder / f"fold_{fold}" / ckpt, slim)
            files[f"{name}/fold_{fold}/checkpoint.pth"] = slim
            files[f"{name}/plans.json"] = folder / "plans.json"
            files[f"{name}/dataset.json"] = folder / "dataset.json"
            models.append({"dir": name, "fold": fold, "checkpoint": "checkpoint.pth", "weight": float(weight),
                           "trained_with": trainer, "configuration": config, "epoch": epoch,
                           "source_sha256": sha256(folder / f"fold_{fold}" / ckpt)})
        recipe = {"schema": 1, "models": models, "mirror": args.mirror, "step": args.step, "postprocess": cfg,
                  "label": args.label}
        if args.fusion != "prob":      # absent means the probability mean (older recipes stay byte-identical)
            recipe["fusion"] = args.fusion
        (temp / "recipe.json").write_bytes(encoded(recipe))
        files["recipe.json"] = temp / "recipe.json"
        for rel in CODE:
            files[f"code/{rel}"] = ROOT / rel
        files["code/launch_sheet.py"] = ROOT / "kaggle/launch_sheet.py"
        wheel_meta = json.loads((WHEELS / "nnunet-wheelhouse.json").read_text(encoding="utf-8"))
        for wheel in sorted(n for n in wheel_meta["sha256"] if n.endswith(".whl")):
            if sha256(WHEELS / wheel) != wheel_meta["sha256"][wheel]:
                raise ValueError(f"Wheel changed: {wheel}")
            files[f"wheelhouse/{wheel}"] = WHEELS / wheel
        for extra in ("nnunet-wheelhouse.json", "constraints.txt"):
            files[f"wheelhouse/{extra}"] = WHEELS / extra
        with ZipFile(WHEELS / "nnunetv2-2.8.1-py3-none-any.whl") as w:
            lic, = [n for n in w.namelist() if n.endswith(".dist-info/licenses/LICENSE")]
            (temp / "nnU-Net-Apache-2.0.txt").write_bytes(w.read(lic))
        files["licenses/nnU-Net-Apache-2.0.txt"] = temp / "nnU-Net-Apache-2.0.txt"
        for notice in args.notice or []:   # e.g. the model card of a credited public checkpoint
            notice = Path(notice)
            if not notice.is_file():
                raise FileNotFoundError(notice)
            files[f"licenses/{notice.parent.name}-{notice.name}"] = notice
        inventory = {"schema": 1, "label": args.label,
                     "members": {n: {"bytes": p.stat().st_size, "sha256": sha256(p)} for n, p in sorted(files.items())}}
        marker_bytes = encoded(inventory)
        staged = temp / "handoff"
        (staged / "dataset").mkdir(parents=True)
        (staged / "kernel").mkdir()
        archive = staged / "dataset" / ARCHIVE
        with ZipFile(archive, "x") as package:
            package.writestr(member(MARKER), marker_bytes)
            for n, p in sorted(files.items()):
                with open(p, "rb") as src, package.open(member(n), "w") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
        marker_sha, archive_sha = hashlib.sha256(marker_bytes).hexdigest(), sha256(archive)
        nb = staged / "kernel" / NOTEBOOK
        nb.write_bytes(encoded(notebook(marker_sha, archive_sha, args.credit)))
        handoff = {"label": args.label, "archive_sha256": archive_sha, "member_inventory_sha256": marker_sha,
                   "archive_bytes": archive.stat().st_size, "notebook_sha256": sha256(nb), "recipe": recipe}
        if args.credit:            # absent for self-trained-only packages (older handoffs stay byte-identical)
            handoff["credit"] = args.credit
        (staged / "handoff.json").write_bytes(encoded(handoff))
        staged.rename(out)
    print(f"staged {out} ({(out / 'dataset' / ARCHIVE).stat().st_size / 2**20:.0f} MiB)")


def bind(args):
    out = args.out.resolve()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,49}", args.owner):
        raise ValueError("Enter the actual lowercase Kaggle account slug")
    handoff = json.loads((out / "handoff.json").read_text(encoding="utf-8"))
    if sha256(out / "dataset" / ARCHIVE) != handoff["archive_sha256"] or sha256(out / "kernel" / NOTEBOOK) != handoff["notebook_sha256"]:
        raise ValueError("Restage: the archive or notebook changed")
    suffix = args.suffix or ""     # e.g. "m7": a separate dataset and notebook, so two packages never share a slug
    if suffix and not re.fullmatch(r"[a-z0-9][a-z0-9]{0,11}", suffix):
        raise ValueError("--suffix: up to 12 lowercase letters or digits")
    dash, space = (f"-{suffix}", f" {suffix}") if suffix else ("", "")
    weights = ("self-trained nnU-Net weights and a credited public nnU-Net checkpoint (see the notebook)"
               if handoff.get("credit") else "self-trained nnU-Net weights")
    dataset_id = f"{args.owner}/{DATA_SLUG}{dash}"
    dataset = {"title": f"Papyrus surface inputs{space}", "id": dataset_id, "licenses": [{"name": "other"}],
               "description": f"Private inference inputs: {weights}, inference code, Linux wheels "
                              "(nnU-Net is Apache-2.0; notices included)."}
    kernel = {"id": f"{args.owner}/{KERNEL_SLUG}{dash}", "title": f"Papyrus surface detection{space}", "code_file": NOTEBOOK,
              "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
              "enable_internet": False, "machine_shape": "NvidiaTeslaT4", "dataset_sources": [dataset_id], "competition_sources": [COMPETITION],
              "kernel_sources": [], "model_sources": [], "docker_image": IMAGE}
    for path, data in ((out / "dataset/dataset-metadata.json", dataset), (out / "kernel/kernel-metadata.json", kernel)):
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != data:
            raise ValueError(f"Conflicting metadata at {path}")
        path.write_bytes(encoded(data))
    print("bound to", args.owner)


def deny_network(event, _args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError("Offline notebook attempted network access")


def replay(args):
    """Run the staged notebook cell against a local input tree (competition folder + this dataset)."""
    out = args.out.resolve()
    book = json.loads((out / "kernel" / NOTEBOOK).read_text(encoding="utf-8"))
    os.environ.update(SCROLL_INPUT=str(args.input.resolve()), SCROLL_OUTPUT=str(args.output.resolve()))
    if args.no_install:
        os.environ["SHEET_REPLAY_NO_INSTALL"] = "1"
    sys.addaudithook(deny_network)
    scope = {"__name__": "__main__"}
    for i, cell in enumerate(book["cells"]):
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), f"notebook:cell-{i}", "exec"), scope)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--model", action="append", required=True, help="FOLDER:FOLD:CHECKPOINT:WEIGHT")
    b.add_argument("--postprocess", type=Path, required=True)
    b.add_argument("--mirror", action="store_true")
    b.add_argument("--step", type=float, default=0.5)
    b.add_argument("--fusion", choices=("prob", "logit"), default="prob", help="how several models are averaged")
    b.add_argument("--label", default="sheet")
    b.add_argument("--credit", default=None,
                   help="sentence crediting public checkpoint(s) in the package (notebook introduction, handoff.json)")
    b.add_argument("--notice", action="append", default=None,
                   help="licence or model-card file to ship under licenses/ (repeatable)")
    n = sub.add_parser("bind")
    n.add_argument("--out", type=Path, required=True)
    n.add_argument("--owner", required=True)
    n.add_argument("--suffix", default=None, help="slug suffix for a second package's own dataset and notebook")
    r = sub.add_parser("replay")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--input", type=Path, required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--no-install", action="store_true")
    a = p.parse_args()
    {"build": build, "bind": bind, "replay": replay}[a.action](a)
