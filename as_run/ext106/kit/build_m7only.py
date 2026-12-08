"""Build (or check) the report-only M7 package for the ext106 kit.

The build is tools/stage_private_sheet.py build with its credit option (handoff.json "credit", the model card under
licenses/), plus a notebook introduction that says what the package holds: one public checkpoint, surface_m7_nnunet,
credited to the 1st-place team; not a package of our own weights and no fusion. Only the markdown introduction differs
from the stock notebook: the code cell is checked against stage_private_sheet.notebook. The package is never bound to a
Kaggle account (no metadata), uploaded or submitted.

    python build_m7only.py --repo <project-drive> --out STAGE --model FOLDER:FOLD:CHECKPOINT:1.0 \
        --postprocess post/cfgs/m7_med15_lut_d2k.json --step 0.5 --label LABEL --credit TEXT --notice MODEL_CARD
    python build_m7only.py --check-stage STAGE [--repo <project-drive>]   exit 1 if the stage does not qualify
"""
import argparse
import hashlib
import importlib.util
import inspect
import json
import re
import sys
from pathlib import Path

NOTEBOOK = Path("kernel") / "papyrus-surface-detection.ipynb"
ARCHIVE = Path("dataset") / "vesuvius-sheet-assets.zip"
# wording of the stock introductions for our own (or fused) packages, which must not describe this package
FORBIDDEN = re.compile(r"self-trained|fused|fusion|\bour models?\b|SSL-pretrained|OpenMind", re.I)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def intro(credit, step, mirror, postprocess_name):
    return ("# Papyrus sheet surface detection: the public 1st-place nnU-Net checkpoint surface_m7_nnunet "
            "(report-only)\n",
            "Attach the Vesuvius Surface Detection competition and the private input dataset. The notebook verifies "
            "the bundled weights, code and Linux wheels, predicts each CT of the competition test folder with this "
            f"single public checkpoint (weight 1.0, {'with' if mirror else 'no'} mirroring, tile step {step:g}), "
            f"applies the post-processing configuration {postprocess_name} and writes "
            "`/kaggle/working/submission.zip`. GPU on, internet off.\n\n",
            f"{credit} All weights in this package come from that checkpoint. The package serves the report-only "
            "scoring on the organizer volumes and is never submitted.\n")


def load_stage_tool(repo):
    sys.dont_write_bytecode = True      # never cache the repository's tool as bytecode (tools/__pycache__ on F:)
    path = Path(repo) / "tools" / "stage_private_sheet.py"
    spec = importlib.util.spec_from_file_location("stage_private_sheet", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if list(inspect.signature(mod.notebook).parameters)[:3] != ["marker_sha", "archive_sha", "credit"]:
        sys.exit(f"{path}: notebook() changed its signature; review build_m7only.py")
    return mod


def problems(stage, credit=None, stock=None):
    stage = Path(stage)
    out = []
    try:
        h = json.loads((stage / "handoff.json").read_text(encoding="utf-8"))
        nb = json.loads((stage / NOTEBOOK).read_text(encoding="utf-8"))
    except (OSError, ValueError) as ex:
        return [f"unreadable stage: {ex}"]
    cells = nb.get("cells", [])
    md = "".join(cells[0]["source"]) if cells and cells[0].get("cell_type") == "markdown" else ""
    bad = FORBIDDEN.search(md)
    if bad:
        out.append(f"the notebook introduction says {bad.group(0)!r} (the stock text of a package of our own or fused weights)")
    if "1st-place" not in md or "surface_m7_nnunet" not in md:
        out.append("the notebook introduction does not credit surface_m7_nnunet to the 1st-place team")
    if not h.get("credit") or "1st-place" not in h["credit"]:
        out.append("handoff.json has no credit sentence naming the 1st-place team")
    if credit is not None and h.get("credit") != credit:
        out.append("handoff.json credit differs from the one given")
    if sha256(stage / NOTEBOOK) != h.get("notebook_sha256"):
        out.append("notebook SHA-256 != handoff.json")
    if sha256(stage / ARCHIVE) != h.get("archive_sha256"):
        out.append("archive SHA-256 != handoff.json")
    models = h.get("recipe", {}).get("models", [])
    if len(models) != 1 or models[0].get("weight") != 1.0:
        out.append(f"recipe holds {len(models)} model(s); expected the one public checkpoint at weight 1.0")
    if stock is not None:
        ref = stock(h["member_inventory_sha256"], h["archive_sha256"], h.get("credit"))
        if cells[1:] != ref["cells"][1:] or nb.get("metadata") != ref.get("metadata"):
            out.append("the code cell differs from the stock notebook of tools/stage_private_sheet.py")
    return out


def build(a):
    tool = load_stage_tool(a.repo)
    stock = tool.notebook
    pp_name = Path(a.postprocess).stem

    def notebook(marker_sha, archive_sha, credit=None):
        nb = stock(marker_sha, archive_sha, credit)
        if nb["cells"][0]["cell_type"] != "markdown":
            raise ValueError("the stock notebook no longer starts with its introduction")
        nb["cells"][0]["source"] = list(intro(credit, a.step, False, pp_name))
        return nb

    tool.notebook = notebook            # build() looks the function up at call time
    tool.build(argparse.Namespace(out=Path(a.out), model=[a.model], postprocess=Path(a.postprocess), mirror=False,
                                  step=a.step, fusion="prob", label=a.label, credit=a.credit, notice=[a.notice]))
    found = problems(a.out, a.credit, stock)
    if found:
        sys.exit("built stage does not qualify: " + "; ".join(found))
    print(f"M7-only stage {a.out}: notebook introduction credits the 1st-place team; code cell = stock; hashes = handoff.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default="<project-drive>")
    p.add_argument("--check-stage")
    p.add_argument("--out"); p.add_argument("--model"); p.add_argument("--postprocess")
    p.add_argument("--step", type=float, default=0.5); p.add_argument("--label")
    p.add_argument("--credit"); p.add_argument("--notice")
    a = p.parse_args()
    if a.check_stage:
        stock = load_stage_tool(a.repo).notebook if Path(a.repo, "tools", "stage_private_sheet.py").is_file() else None
        found = problems(a.check_stage, None, stock)
        for f in found:
            print(f"{a.check_stage}: {f}")
        if found:
            sys.exit(1)
        print(f"{a.check_stage}: OK (M7-only introduction, 1st-place credit, hashes = handoff.json"
              f"{', code cell = stock' if stock else ''})")
        return
    missing = [k for k in ("out", "model", "postprocess", "label", "credit", "notice") if not getattr(a, k)]
    if missing:
        p.error("build needs --" + ", --".join(missing))
    build(a)


if __name__ == "__main__":
    main()
