#!/usr/bin/env python3
"""Merge a frozen inference choice with a separately tuned post-processing: the input of tools/final/build_from_choice.sh.

    source tools/env.sh
    $MPY tools/final/make_choice.py CHOICE TUNE_DIR OUT [--plane-fill-off] [--grid-label TEXT]
        [--swap-192-dir DIR [--swap-192-fold N]] [--candidate NAME] [--replay-ids ID ID] [--remerge]

    (any Python with numpy and scipy works, e.g. the training venv's python; WORK_DIR comes from .env or the
    environment and locates the stored probabilities)

CHOICE    final_choice.json written by train/transition_ft.sh: models, mirror, step, validation_candidate, and a
          post-processing tuned on the original labels. A choice that already has "provenance" (an output of this
          tool) is refused unless --remerge.
TUNE_DIR  an nnunet_comparison.tune_postprocess output folder; its best.json replaces "postprocess" (package 1: grid v6
          on the candidate's validation probabilities against the hole-filled labels of tools/make_closed_labels.py).
OUT       the merged choice; it must not exist (its folder is created). It adds "postprocess_grid" (--grid-label),
          "replay_ids" and "provenance" (SHA-256 of both inputs and the replaced post-processing).
          build_from_choice.sh refuses a choice without "provenance" unless ALLOW_UNMERGED=1.

Checks before writing: every model entry is complete; the post-processing loads strictly as a PostConfig (an unknown
key fails here, not at the end of the build); the replay CTs are two validation CTs of configs/splits/split.csv; and
$WORK_DIR/prob/<candidate> or $WORK_DIR/prob/vm_<candidate> holds <id>.npy for both of them, so that the build's mask
check (tools/replay_match.py) can run.

--swap-192-dir DIR puts another results folder (fold --swap-192-fold, default 2) in place of the single 3d_fullres_192
member, whose checkpoint must be a file name in that folder: the ft192all variant (train/ft192all). That changes the
weights, so --candidate must name the stored probabilities of the swapped package. Fold 2 also trains on the 13
validation CTs of scroll 53997, so its replay CTs must come from scroll 44430, e.g. --replay-ids 2770853879 2544642863
(320^3 and 256^3, like the default pair).

--remerge merges an already merged choice again, on purpose (e.g. the plane-fill amendment of a merged choice). The
provenance keeps the chain: vm_choice, vm_choice_sha256, vm_raw_postprocess, vm_raw_grid (and swap) are carried over
from the input's provenance, and "remerged_from" records the merged input (path, SHA-256, the post-processing it
replaces and its whole provenance). Without --replay-ids the input's replay_ids are kept; if the input was swapped,
its replay CTs must still avoid scroll 53997.

Paths in the provenance: a file inside $WORK_DIR is written as $WORK_DIR/...; any other path (e.g. a copy in a
temporary folder) stays absolute, and a NOTE names each one. Merge from files under $WORK_DIR, or redact those paths
before the merged choice ships (e.g. as configs/final_choice.json).
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SPLIT = REPO / "configs" / "splits" / "split.csv"
REPLAY_IDS = ("3978531923", "2544642863")   # the default pair: 320^3 of scroll 53997, 256^3 of scroll 44430
SWAP_TRAINED_SCROLL = "53997"               # fold 2 (ft192all) trains on this scroll's validation CTs


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def work_dir() -> Path:
    return Path(os.environ.get("WORK_DIR") or Path.home() / "vesuvius-work")


def shown(path: Path) -> str:
    """A path as recorded in the provenance: $WORK_DIR/... inside the work folder, otherwise absolute."""
    p = path.resolve()
    try:
        return "$WORK_DIR/" + p.relative_to(work_dir().resolve()).as_posix()
    except ValueError:
        return str(p)


def absolute_paths(d: dict, where: str = "") -> list:
    """(key, path) of every recorded path that stayed absolute (outside $WORK_DIR), nested records included."""
    found = []
    for k, v in d.items():
        if isinstance(v, dict):
            found += absolute_paths(v, f"{where}{k}.")
        elif isinstance(v, str) and v.startswith("/"):
            found.append((where + k, v))
    return found


def refuse_trained_scroll(ids: list, split: dict) -> None:
    """A swapped (fold 2) member trained on the scroll-53997 validation CTs: they cannot be replayed."""
    seen = [i for i in ids if split[i]["scroll_id"] == SWAP_TRAINED_SCROLL]
    if seen:
        sys.exit(f"the swapped member trained on the scroll-{SWAP_TRAINED_SCROLL} CTs (replay CTs {seen}): "
                 "replay scroll-44430 CTs, e.g. --replay-ids 2770853879 2544642863")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("choice", type=Path, help="final_choice.json written by train/transition_ft.sh")
    ap.add_argument("tune_dir", type=Path, help="tune_postprocess output folder holding best.json")
    ap.add_argument("out", type=Path, help="merged choice to write (must not exist)")
    ap.add_argument("--plane-fill-off", action="store_true",
                    help="ship the tuned post-processing with plane_fill off (an amendment, recorded in postprocess_grid)")
    ap.add_argument("--grid-label", default="v6, hole-filled labels",
                    help="how TUNE_DIR was tuned, stored as postprocess_grid (default: %(default)s)")
    ap.add_argument("--swap-192-dir", help="results folder that replaces the 3d_fullres_192 member's dir (ft192all)")
    ap.add_argument("--swap-192-fold", default="2", help="fold of the swapped member (default: %(default)s)")
    ap.add_argument("--candidate", help="validation_candidate override: the stored probabilities of exactly the "
                                        "packaged models (required with --swap-192-dir)")
    ap.add_argument("--replay-ids", nargs=2, metavar="ID",
                    help="the two validation CTs that build_from_choice.sh replays (default: "
                         f"{' '.join(REPLAY_IDS)}; with --remerge, the replay_ids of the merged input)")
    ap.add_argument("--remerge", action="store_true",
                    help="accept an already merged choice as CHOICE; the provenance keeps the chain back to "
                         "transition_ft.sh's choice")
    return ap.parse_args(argv)


def main(argv=None) -> dict:
    a = parse_args(argv)
    if a.out.exists():
        sys.exit(f"{a.out} exists: choose a new name")
    c = json.loads(a.choice.read_text())
    prev = None   # the provenance of a merged input (--remerge)
    if "provenance" in c:   # train/transition_ft.sh never writes it: an output of this tool, or a damaged file
        prev = c["provenance"]
        if not isinstance(prev, dict) or not prev:
            sys.exit(f"{a.choice} has an empty provenance ({prev!r}): neither a choice of train/transition_ft.sh "
                     "nor a merged choice; regenerate it")
        if not a.remerge:
            sys.exit(f"{a.choice} is already a merged choice (merged from {prev.get('vm_choice')}): pass the "
                     "final_choice.json of train/transition_ft.sh, or --remerge to merge it again on purpose")
    for k in ("validation_candidate", "models", "mirror", "step"):
        if k not in c:
            sys.exit(f"{a.choice}: the choice lacks {k}")
    if not c["models"]:
        sys.exit(f"{a.choice}: the choice has no models")
    for m in c["models"]:
        for k in ("dir", "fold", "checkpoint", "weight"):
            if k not in m:
                sys.exit(f"model entry lacks {k}: {m}")
    best = a.tune_dir / "best.json"
    post = json.loads(best.read_text())
    if a.plane_fill_off:
        post["plane_fill"] = False
    from nnunet_comparison.sheet_postprocess import PostConfig
    try:
        PostConfig(**post)   # strict, as tools/replay_match.py loads it: an unknown key fails here
    except TypeError as e:
        sys.exit(f"{best} does not load strictly as a PostConfig: {e}")

    if a.replay_ids:
        ids = [str(i) for i in a.replay_ids]
    elif prev and c.get("replay_ids"):
        ids = [str(i) for i in c["replay_ids"]]   # --remerge keeps the replay CTs of the merged input
    else:
        ids = list(REPLAY_IDS)
    if len(ids) != 2 or len(set(ids)) != 2:
        sys.exit(f"--replay-ids must name two different CTs, not {ids}")
    split = {r["id"]: r for r in csv.DictReader(SPLIT.open(newline=""))}
    for i in ids:
        role = split.get(i, {}).get("role", "not listed")
        if not role.startswith("val_"):
            sys.exit(f"replay CT {i} is not a validation CT of configs/splits/split.csv (role: {role})")

    out = copy.deepcopy(c)
    out["postprocess"] = post
    out["postprocess_grid"] = a.grid_label + (" (plane_fill off: amendment)" if a.plane_fill_off else "")
    if prev:   # --remerge: the chain goes back to transition_ft.sh's choice and its raw post-processing
        out["provenance"] = {"vm_choice": prev.get("vm_choice"), "vm_choice_sha256": prev.get("vm_choice_sha256"),
                             "tune_best": shown(best), "tune_best_sha256": sha256(best),
                             "vm_raw_postprocess": prev.get("vm_raw_postprocess"),
                             "vm_raw_grid": prev.get("vm_raw_grid"),
                             "remerged_from": {"choice": shown(a.choice), "choice_sha256": sha256(a.choice),
                                               "postprocess": c.get("postprocess"),
                                               "postprocess_grid": c.get("postprocess_grid"), "provenance": prev}}
        if "swap" in prev:
            out["provenance"]["swap"] = prev["swap"]
    else:
        out["provenance"] = {"vm_choice": shown(a.choice), "vm_choice_sha256": sha256(a.choice),
                             "tune_best": shown(best), "tune_best_sha256": sha256(best),
                             "vm_raw_postprocess": c.get("postprocess"), "vm_raw_grid": c.get("postprocess_grid")}
    if a.swap_192_dir:
        hit = [m for m in out["models"] if m.get("configuration") == "3d_fullres_192"]
        if len(hit) != 1:
            sys.exit(f"expected exactly one 3d_fullres_192 member, found {len(hit)}")
        if str(hit[0]["checkpoint"]).startswith("/"):   # the build would still load that file, whatever the folder
            sys.exit(f"the 3d_fullres_192 member's checkpoint is an absolute path ({hit[0]['checkpoint']}): "
                     "swapping its folder would keep those weights")
        hit[0]["dir"], hit[0]["fold"] = a.swap_192_dir, str(a.swap_192_fold)
        out["provenance"]["swap"] = f"3d_fullres_192 member -> {a.swap_192_dir} fold {a.swap_192_fold}"
        refuse_trained_scroll(ids, split)
        if not a.candidate:
            sys.exit("a swap changes the weights: give --candidate (stored probabilities of the swapped package "
                     "on both replay CTs)")
    elif prev and "swap" in prev:   # a merged input that was swapped: its member trained on scroll 53997 as well
        refuse_trained_scroll(ids, split)
    if a.candidate:
        out["validation_candidate"] = a.candidate
    out["replay_ids"] = ids

    cand = out["validation_candidate"]
    prob = work_dir() / "prob"
    pdir = next((p for p in (prob / cand, prob / f"vm_{cand}") if p.is_dir()), None)
    missing = [i for i in ids if pdir is None or not (pdir / f"{i}.npy").is_file()
               or (pdir / f"{i}.npy").stat().st_size == 0]
    if missing:
        sys.exit(f"no stored probabilities of {cand} for replay CTs {missing} "
                 f"(looked in {prob / cand} and {prob / ('vm_' + cand)})")
    a.out.parent.mkdir(parents=True, exist_ok=True)   # e.g. $WORK_DIR/kaggle before the first build
    with a.out.open("x") as f:
        f.write(json.dumps(out, indent=2) + "\n")
    print(f"wrote {a.out}: candidate {cand} ({pdir}), {len(out['models'])} model(s), mirror {out['mirror']}, "
          f"step {out['step']}, plane_fill {post.get('plane_fill')}, median_iter {post.get('median_iter')}, "
          f"t_low {post.get('t_low')}, replay {' '.join(ids)}")
    noted = set()
    for key, path in absolute_paths(out["provenance"]):
        if path not in noted:
            noted.add(path)
            print(f"NOTE: provenance {key} is outside $WORK_DIR and stays absolute: {path} (redact it before this "
                  "choice ships, e.g. as configs/final_choice.json)", file=sys.stderr)
    return out


if __name__ == "__main__":
    main()
