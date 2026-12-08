#!/usr/bin/env python3
"""make_p1_choice.py VM_CHOICE TUNE_DIR|- OUT [--postprocess-from CHOICE [--allow-key-change]] [--plane-fill-off]
                    [--closing-off] [--step 0.5] [--swap-192-dir DIR --swap-192-fold N [--swap-192-checkpoint NAME]]
                    [--candidate NAME] [--replay-ids ID ID] [--work DIR]

Package-1 choice file for vm/build_from_choice.sh: the VM's logs/compare192/final_choice.json (models, mirror, step,
validation_candidate) with "postprocess" replaced by the closed-label grid-v6 result TUNE_DIR/best.json
(post/p1_<base>_closed_v6, scratch/p1_early.sh). Records provenance (SHA-256 of both inputs, the VM's raw-label config).
Checks before writing: the config loads strictly (as tools/replay_match.py loads it), and prob/<candidate> or
prob/vm_<candidate> holds both replay CTs (otherwise build_from_choice.sh fails or silently skips its replay check).
A package trained on the scroll-53997 CTs (ft192all swap) must replay scroll-44430 CTs: --replay-ids 2770853879 2544642863
(320^3 and 256^3, like the default pair); the ids are written as "replay_ids" and vm/build_from_choice.sh replays them.
Run with PYTHONPATH=<project-drive> and the metric venv python.

Candidate check (4 Dec 19:49, review BUILD-3): the <id>.json of every replay CT in the candidate folder must say mirror and
step equal to the package's, the checkpoint file name of the FIRST packaged model, and its results-* folder when both
paths have one. fuse_probs copies the first input's json, so a several-model package needs the FUSED folder (first
input = first model, the order of "models").
Changes of 4 Dec 20:31 (Saturday clarifications 1, 4, 8; review BUILD-V1, BUILD-V2):
 --postprocess-from CHOICE: "postprocess" and "postprocess_grid" come from another choice file instead of
   TUNE_DIR/best.json (TUNE_DIR is then '-'): package A's merged choice, so that a swapped package ships exactly A's
   post-processing (clarification 4), or the raw VM final_choice.json when A was built with ALLOW_UNMERGED=1 (labelled
   "<grid>, raw labels (VM)"). The source's SHA-256 and its own provenance are recorded; the strict load still applies.
 --closing-off: close_r 0.0 and close_guard false (clarification 8: Kaggle time); like --plane-fill-off it is written
   into postprocess_grid and provenance.
 --swap-192-config NAME: the swapped member's configuration (default: keep 3d_fullres_192), e.g. 3d_fullres_256b1 for
   package 4 (logs/decision_bar.md, 5 Dec 20:53); the build stages the configuration the checkpoint itself names, so this
   field must agree with it (recorded as provenance.swap_config).
 --swap-192-checkpoint NAME: the swapped 3d_fullres_192 member's checkpoint file (default: keep the member's name), e.g.
   checkpoint_final_ema.pth for ft192c. A member whose checkpoint is a path needs it (the path would not follow the swap).
 The scroll-53997 replay refusal applies only to a swapped model trained on those CTs: a results-ft192all folder or fold 2
   (split_fold2.py: fold 1's training cases + its 13 scroll-53997 validation CTs). A fold-1 laptop folder (ft192c) may
   replay the default pair.
 A model dir under /mnt/ or /home/ is a laptop folder (as build_from_choice.sh reads it): plans.json, dataset.json and
   fold_N/<checkpoint> must exist here, so a VM folder mistyped as /home/... fails now (write VM folders as /root/...).
 The post-processing key (sha1[:16] of PostConfig.to_json(), as shipped_postprocess.txt prints it) is printed and
   recorded; with --postprocess-from a key that differs from the source's is reported.
 --work DIR: the folder holding prob/ (default ~/vesuvius-work; tests use a temporary folder).
Changes of 4 Dec 22:40 (decision_bar 22:13 operational definitions; review MPC-1 to MPC-4):
 With --postprocess-from, a key that differs from the source's now FAILS (it was only reported): B, P2-a and C ship
   exactly package A's post-processing (clarification 4, enforced since 22:13). --allow-key-change accepts the difference
   on purpose and records it as provenance.key_change; it is refused with --swap-192-dir (B, P2-a and C keep A's key) and
   covers only the --closing-off change (rule 5's runner-up, clarification 8's time fallback), not --plane-fill-off.
 --step 0.5: clarification 8's second fallback (step 0.5 instead of 0.33, after the closing steps were dropped: refused
   while the post-processing still closes, close_r > 0). Writes "step" 0.5 and records provenance.step_change (step
   before/after, reason). Needs --candidate (the step-0.5 folder of the same models, not the choice's own candidate); the
   candidate check then requires each replay CT's .json to say step 0.5 (a missing .json fails instead of a NOTE).
 A swap refuses --candidate equal to the input choice's own validation_candidate (also written vm_<name>): the fused
   json carries only the first member's metadata, so the unswapped folder would pass the candidate check.
 TUNE_DIR mode labels the grid from TUNE_DIR/report.json's "grid" (tune_postprocess's grid name, e.g. v7 -> "v7,
   hole-filled labels") when present, else "v6, hole-filled labels" as before; a label taken from report.json is recorded
   as provenance.postprocess_grid_source. A folder named ..._v<N> whose label says another grid gets a WARNING.
Changes of 5 Dec 00:07 (review V1 to V3 of the 22:40 tools; "provenance": null):
 A swap (B, P2-a, C) needs --postprocess-from <A choice>, the file package A was built from: TUNE_DIR mode is refused,
   since nothing there compares the key with A's. The swapped package's step and mirroring must equal that choice's
   (FAIL otherwise); the only step change allowed is a recorded --step 0.5 (provenance.step_change) when package A itself
   has step 0.5. The comparison is recorded as provenance.package_a.
 TUNE_DIR mode, report.json without a grid name (or no report.json): the label comes from the folder name's trailing
   _v<N> (post/p1_<base>_closed_v7 -> "v7, hole-filled labels"), recorded as provenance.postprocess_grid_source; a
   _v6 or unsuffixed folder keeps "v6, hole-filled labels" without a source, as before.
 "provenance": null, {} or a non-object counts as not merged (as in vm/build_from_choice.sh). A VM_CHOICE with it is
   read as a raw VM choice (no traceback). A --postprocess-from source with it FAILS: that source must be package A's
   merged choice, or the raw VM final_choice.json (transition_ft.sh writes no provenance key) when A was built with
   ALLOW_UNMERGED=1."""
import argparse, hashlib, json, re, sys
from pathlib import Path

REPLAY_IDS = ("3978531923", "2544642863")   # default pair replayed by build_from_choice.sh (320^3 scroll 53997, 256^3 44430)
SCROLL_53997 = {"3978531923"}               # (only this one of the default pair is a scroll-53997 CT)
GRID_V6 = "v6, hole-filled labels"
PLANE_NOTE = " (plane_fill off: amendment)"
CLOSE_NOTE = " (closing off: Kaggle time)"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rtag(p):   # results-* folder of a model path (VM or laptop copy), None for other folders
    m = re.search(r"/(results-[^/]+)/", str(p) + "/")
    return m.group(1) if m else None


def laptop(d):   # vm/build_from_choice.sh: a model dir under /mnt/ or /home/ is a laptop folder, anything else a VM folder
    return str(d).startswith(("/mnt/", "/home/"))


def nonempty(p):   # like bash [ -s ] (follows symlinks)
    return p.is_file() and p.stat().st_size > 0


def vmless(name):   # prob/<name> and prob/vm_<name> are the same candidate (the lookup below tries both)
    name = str(name)
    return name[3:] if name.startswith("vm_") else name


def merged(d):   # a merged choice carries a non-empty provenance object (vm/build_from_choice.sh's MERGED rule)
    return isinstance(d.get("provenance"), dict) and bool(d["provenance"])


def folder_grid(tune_dir, why):   # no grid name in report.json: the folder's trailing _v<N> (p1_early's ..._closed_v<N>)
    v = re.search(r"_(v[0-9]+)$", Path(tune_dir).name)
    if v and v.group(1) != "v6":   # v6 is the default label: no source, as before
        return f"{v.group(1)}, hole-filled labels", f"folder name {Path(tune_dir).name} ({why})"
    return GRID_V6, None


def grid_of(tune_dir):   # (label, source): TUNE_DIR/report.json's "grid" (tune_postprocess's grid name) when present
    rep = Path(tune_dir) / "report.json"
    if not rep.exists():
        return folder_grid(tune_dir, "no report.json")
    try:
        name = json.loads(rep.read_text()).get("grid")
    except (OSError, ValueError, AttributeError) as e:
        sys.exit(f"{rep} cannot be read as a tune_postprocess report ({e}), so its grid name is unknown")
    if name is None:
        return folder_grid(tune_dir, "its report.json names no grid")
    if not isinstance(name, str) or not name.strip() or any(ord(ch) < 32 for ch in name):
        sys.exit(f"{rep}: grid {name!r} is not a grid name")
    name = name.strip()
    return (name if name.endswith("labels") else f"{name}, hole-filled labels"), str(rep)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("vm_choice", type=Path)
ap.add_argument("tune_dir", help="closed-label tuning folder (its best.json); '-' with --postprocess-from")
ap.add_argument("out", type=Path)
ap.add_argument("--postprocess-from", type=Path, metavar="CHOICE",
                help="take postprocess and postprocess_grid from this choice file (package A's merged choice, or the raw "
                     "VM final_choice.json when A was built with ALLOW_UNMERGED=1) instead of TUNE_DIR/best.json")
ap.add_argument("--plane-fill-off", action="store_true", help="decision_bar amendment (b) or (c) failed")
ap.add_argument("--closing-off", action="store_true",
                help="close_r 0.0 and close_guard false (decision_bar clarification 8: Kaggle time)")
ap.add_argument("--allow-key-change", action="store_true",
                help="with --postprocess-from: accept a key that differs from the source's, on purpose (decision_bar 22:13: "
                     "only rule 5's runner-up, dropping the closing steps for Kaggle time); recorded as provenance.key_change")
ap.add_argument("--step", type=float, metavar="0.5",
                help="tile step 0.5 instead of the choice's 0.33 (decision_bar clarification 8's second fallback, after "
                     "--closing-off); recorded as provenance.step_change; needs --candidate (the step-0.5 folder)")
ap.add_argument("--swap-192-dir", help="results folder replacing the 3d_fullres_192 member's dir: a VM folder written as "
                "/root/vesuvius-work/..., or a laptop folder under /mnt/ or /home/ (plans.json, dataset.json, fold_N/<ck>)")
ap.add_argument("--swap-192-fold", default="2", help="fold of the swapped member (default %(default)s = ft192all; ft192c: 1)")
ap.add_argument("--swap-192-checkpoint", metavar="NAME",
                help="checkpoint file name of the swapped member (default: keep the member's), e.g. checkpoint_final_ema.pth")
ap.add_argument("--swap-192-config", metavar="NAME",
                help="configuration of the swapped member (default: keep 3d_fullres_192), e.g. 3d_fullres_256b1 (package 4)")
ap.add_argument("--candidate", help="validation_candidate override (a prob folder of exactly the packaged models)")
ap.add_argument("--replay-ids", nargs=2, default=list(REPLAY_IDS), help="the two CTs to replay (default %(default)s)")
ap.add_argument("--work", type=Path, default=Path.home() / "vesuvius-work", help="folder holding prob/ (default %(default)s)")
a = ap.parse_args()
W = a.work
if a.out.exists():
    sys.exit(f"{a.out} exists: choose a new name")
if len(set(a.replay_ids)) != 2:
    sys.exit(f"--replay-ids must name two different CTs: {a.replay_ids}")
c = json.loads(a.vm_choice.read_text())
for k in ("validation_candidate", "models", "mirror", "step"):
    if k not in c:
        sys.exit(f"VM choice lacks {k}")
if not c["models"]:
    sys.exit("VM choice has no models")
for m in c["models"]:
    for k in ("dir", "fold", "checkpoint", "weight"):
        if k not in m:
            sys.exit(f"model entry lacks {k}: {m}")
if a.allow_key_change and not a.postprocess_from:
    sys.exit("--allow-key-change needs --postprocess-from (it accepts a key that differs from that choice's)")
if a.swap_192_dir and not a.postprocess_from:   # review V2: TUNE_DIR mode never compares the key with A's
    sys.exit("a swapped package (B, P2-a, C) ships package A's post-processing, step and mirroring (decision_bar "
             "clarification 4, enforced since 22:13): give TUNE_DIR as '-' and --postprocess-from <A choice>, the file "
             "package A was built from")
src, grid_src = None, None
if a.postprocess_from:
    if a.tune_dir != "-":
        sys.exit("--postprocess-from replaces TUNE_DIR/best.json: give TUNE_DIR as '-'")
    src = json.loads(a.postprocess_from.read_text())
    if "provenance" in src and not merged(src):   # neither make_p1_choice.py's output nor transition_ft.sh's
        sys.exit(f"{a.postprocess_from} has \"provenance\": {json.dumps(src['provenance'])[:60]}, so it is not a merged "
                 "choice (make_p1_choice.py writes a non-empty provenance; vm/build_from_choice.sh builds such a file "
                 "only with ALLOW_UNMERGED=1), and not the raw VM final_choice.json either (transition_ft.sh writes no "
                 "provenance key): give package A's merged choice, or the raw final_choice.json when A was built with "
                 "ALLOW_UNMERGED=1")
    post = src.get("postprocess")
    if not isinstance(post, dict) or not post:
        sys.exit(f"{a.postprocess_from} has no postprocess (a build of it shipped the frozen default): "
                 "give a TUNE_DIR whose best.json holds the shipped config instead")
    post = dict(post)
    grid = str(src.get("postprocess_grid") or "unknown grid")
    if not merged(src):   # a raw VM choice (transition_ft.sh): its grid ran on the raw labels
        grid += ", raw labels (VM)"
elif a.tune_dir == "-":
    sys.exit("TUNE_DIR '-' needs --postprocess-from CHOICE")
else:
    post = json.loads((Path(a.tune_dir) / "best.json").read_text())
    grid, grid_src = grid_of(a.tune_dir)
    vdir = re.search(r"_(v[0-9]+)$", Path(a.tune_dir).name)
    if vdir and not grid.startswith(vdir.group(1) + ","):
        print(f"WARNING: {a.tune_dir} is named for grid {vdir.group(1)}, but the label is '{grid}' "
              f"({'from ' + grid_src if grid_src else 'its report.json names no grid'})", file=sys.stderr)
before = dict(post)
if a.plane_fill_off:
    post["plane_fill"] = False
if a.closing_off:
    post["close_r"], post["close_guard"] = 0.0, False
for flag, note in ((a.plane_fill_off, PLANE_NOTE), (a.closing_off, CLOSE_NOTE)):
    if flag and note not in grid:
        grid += note
from nnunet_comparison.sheet_postprocess import PostConfig


def key_of(d):   # strict: an unknown key raises here, not at the end of the build
    return hashlib.sha1(PostConfig(**d).to_json().encode()).hexdigest()[:16]


key = key_of(post)
out = dict(c)
out["postprocess"] = post
out["postprocess_grid"] = grid
prov = {"vm_choice": str(a.vm_choice), "vm_choice_sha256": sha(a.vm_choice)}
if src is None:
    prov.update({"tune_best": str(Path(a.tune_dir) / "best.json"), "tune_best_sha256": sha(Path(a.tune_dir) / "best.json")})
    if grid_src:   # the grid label came from TUNE_DIR/report.json
        prov["postprocess_grid_source"] = grid_src
else:
    prov.update({"tune_best": None, "tune_best_sha256": None})
prov.update({"vm_raw_postprocess": c.get("postprocess"), "vm_raw_grid": c.get("postprocess_grid")})
if merged(c):   # VM_CHOICE is itself a merged choice: keep its chain and the raw VM config it recorded
    prov.update({"vm_raw_postprocess": c["provenance"].get("vm_raw_postprocess"),
                 "vm_raw_grid": c["provenance"].get("vm_raw_grid"), "vm_choice_provenance": c["provenance"]})
if src is not None:
    src_key = key_of(before)
    prov.update({"postprocess_from": str(a.postprocess_from), "postprocess_from_sha256": sha(a.postprocess_from),
                 "postprocess_from_grid": src.get("postprocess_grid"), "postprocess_from_merged": merged(src),
                 "postprocess_from_key": src_key, "postprocess_from_provenance": src.get("provenance")})
    if src_key != key:   # decision_bar 22:13: clarification 4's equal key is enforced for B, P2-a and C
        stop = None
        if not a.allow_key_change:
            stop = ("B, P2-a and C ship exactly package A's (decision_bar clarification 4, enforced since 22:13): drop "
                    "the flag; only rule 5's runner-up may drop the closing steps for Kaggle time (clarification 8), "
                    "with --allow-key-change on purpose")
        elif a.swap_192_dir:
            stop = ("a swapped package (B, P2-a or C, package A's model structure) keeps A's key: --allow-key-change "
                    "does not apply to a swap")
        elif a.plane_fill_off and key_of(dict(before, plane_fill=False)) != src_key:
            stop = ("--allow-key-change covers only clarification 8's --closing-off (rule 5's runner-up), not "
                    "--plane-fill-off")
        if stop:
            sys.exit(f"the post-processing would differ from {a.postprocess_from} (key {key} vs {src_key}): {stop}")
        prov["key_change"] = {"key_before": src_key, "key_after": key, "allowed_by": "--allow-key-change",
                              "reason": "decision_bar 22:13: rule 5's runner-up drops the closing steps where "
                                        "clarification 8's Kaggle-time fallback requires it"}
        print(f"WARNING: the post-processing differs from {a.postprocess_from} (key {key} vs {src_key}); accepted with "
              "--allow-key-change (rule 5's runner-up, clarification 8) and recorded as provenance.key_change",
              file=sys.stderr)
if a.plane_fill_off:
    prov["plane_fill_off"] = {"plane_fill_before": before.get("plane_fill"),
                              "reason": "decision_bar plane-fill amendment (b) or (c) failed"}
if a.closing_off:
    prov["closing_off"] = {"close_r_before": before.get("close_r"), "close_guard_before": before.get("close_guard"),
                           "reason": "decision_bar clarification 8 (Kaggle time)"}
prov["postprocess_key"] = key
out["provenance"] = prov
if a.swap_192_checkpoint and not a.swap_192_dir:
    sys.exit("--swap-192-checkpoint needs --swap-192-dir")
if a.swap_192_config and not a.swap_192_dir:
    sys.exit("--swap-192-config needs --swap-192-dir")
if a.swap_192_dir:
    hit = [m for m in out["models"] if m.get("configuration") == "3d_fullres_192"]
    if len(hit) != 1:
        sys.exit(f"expected exactly one 3d_fullres_192 member, found {len(hit)}")
    old = dict(hit[0])
    if not a.swap_192_checkpoint and "/" in str(old["checkpoint"]):
        sys.exit(f"the 3d_fullres_192 member's checkpoint is a path ({old['checkpoint']}), which would not follow the "
                 "swap: give --swap-192-checkpoint NAME")
    hit[0]["dir"], hit[0]["fold"] = a.swap_192_dir, str(a.swap_192_fold)
    if a.swap_192_checkpoint:
        hit[0]["checkpoint"] = a.swap_192_checkpoint
    if a.swap_192_config:
        if a.swap_192_config.rstrip("/").split("/")[-1] != a.swap_192_config or not a.swap_192_config.startswith("3d_fullres"):
            sys.exit(f"--swap-192-config {a.swap_192_config}: give a configuration name such as 3d_fullres_256b1")
        if not str(a.swap_192_dir).rstrip("/").endswith("__" + a.swap_192_config):
            sys.exit(f"--swap-192-config {a.swap_192_config} does not match the swapped folder {a.swap_192_dir} "
                     "(nnU-Net names it <trainer>__<plans>__<configuration>)")
        hit[0]["configuration"] = a.swap_192_config
        out["provenance"]["swap_config"] = {"before": old.get("configuration"), "after": a.swap_192_config,
                                            "reason": "package 4 (logs/decision_bar.md, 5 Dec 20:53): the 192^3 member "
                                                      "replaced by a 256^3-patch fine-tune of the same recipe"}
    out["provenance"]["swap"] = (f"3d_fullres_192 member -> {a.swap_192_dir} fold {a.swap_192_fold}"
                                 + (f" checkpoint {a.swap_192_checkpoint}" if a.swap_192_checkpoint else "")
                                 + (f" configuration {a.swap_192_config}" if a.swap_192_config else ""))
    out["provenance"]["swap_replaced"] = old
    # trained on the scroll-53997 CTs: ft192all (results-ft192all; fold 2 = fold 1's training cases + its 13 scroll-53997
    # validation CTs). A fold-1 model in a laptop folder (ft192c) is not, and may replay the default pair.
    if ("ft192all" in a.swap_192_dir or str(a.swap_192_fold) == "2") and SCROLL_53997 & set(a.replay_ids):
        sys.exit("an ft192all package trained on the scroll-53997 CTs: pass --replay-ids 2770853879 2544642863 "
                 f"(swapped member: {a.swap_192_dir} fold {a.swap_192_fold}; a fold-1 model such as ft192c: --swap-192-fold 1)")
    if a.candidate and vmless(a.candidate) == vmless(c["validation_candidate"]):
        sys.exit(f"--candidate {a.candidate} is the input choice's own validation_candidate, i.e. the unswapped package's "
                 f"probabilities (swapped member: {a.swap_192_dir} fold {a.swap_192_fold}): give the swapped package's own "
                 "folder (ft192all: its 9-CT folder, or its fusion with the 128^3 member; ft192c: its prediction or fusion)")
    if not a.candidate:
        sys.exit("a swap changes the weights: give --candidate (probabilities of the swapped package on both replay CTs)")
if a.step is not None:   # decision_bar clarification 8's second fallback (Kaggle time): step 0.5 instead of 0.33
    if abs(a.step - 0.5) > 1e-9:
        sys.exit(f"--step {a.step:g}: clarification 8's only step fallback is 0.5")
    if float(c["step"]) >= 0.5 - 1e-9:
        sys.exit(f"the choice already has step {c['step']}: --step 0.5 replaces a finer step (0.33); drop the flag")
    if PostConfig(**post).close_r > 0:
        sys.exit(f"step 0.5 is clarification 8's second fallback: drop the closing steps first (--closing-off; this "
                 f"post-processing still closes with close_r {post.get('close_r')})")
    if not a.candidate:
        sys.exit("--step changes the predictions: give --candidate (the step-0.5 folder of the same models, e.g. the "
                 "choice's candidate without _s33)")
    if vmless(a.candidate) == vmless(c["validation_candidate"]):
        sys.exit(f"--candidate {a.candidate} is the input choice's own validation_candidate, predicted at step "
                 f"{c['step']}: give the step-0.5 folder of the same models")
    out["provenance"]["step_change"] = {"step_before": c["step"], "step_after": 0.5,
                                        "reason": "decision_bar clarification 8 (Kaggle time): step 0.5 instead of 0.33, "
                                                  "after the closing steps were dropped"}
    out["step"] = 0.5
# review V1, narrowed 5 Dec 01:00 (round-4 review R4-1): step and mirroring are compared with package A only when A has
# the 3d_fullres_192 slot that is swapped (B, C, P2-a built on A). In clarification 9's fallback A is the 128^3 model
# alone; there P2-a is the late VM choice with ft192all in its 192^3 slot and keeps that choice's step and mirroring
# (10:10 ft192all rule); only the key must equal A's (checked above), and the candidate check ties the 9-CT folder
# to the package's own step and mirroring.
a_has_192 = bool(a.swap_192_dir) and isinstance(src, dict) and any(
    isinstance(m, dict) and m.get("configuration") == "3d_fullres_192" for m in (src.get("models") or []))
if a.swap_192_dir and not a_has_192:
    out["provenance"]["package_a"] = {"choice": str(a.postprocess_from), "step": src.get("step"), "mirror": src.get("mirror"),
                                      "postprocess_key": src_key, "has_192_slot": False,
                                      "note": "clarification 9 fallback: A has no 3d_fullres_192 member; step and mirroring "
                                              "follow the VM choice given as VM_CHOICE (10:10 ft192all rule); key equal to A's"}
if a.swap_192_dir and a_has_192:   # review V1: B, P2-a and C ship package A's step and mirroring (src is A's choice)
    try:
        a_step = float(src["step"])
    except (KeyError, TypeError, ValueError):
        sys.exit(f"{a.postprocess_from} names no numeric step ({src.get('step')!r}), so the swapped package cannot be "
                 "compared with package A: give the file package A was built from")
    if "mirror" not in src:
        sys.exit(f"{a.postprocess_from} names no mirror, so the swapped package cannot be compared with package A: give "
                 "the file package A was built from")
    diff = []
    if abs(float(out["step"]) - a_step) > 1e-9:
        if a.step is not None:
            fix = f"drop --step: package A ships step {src['step']}"
        elif abs(a_step - 0.5) < 1e-9:
            fix = "give --step 0.5, recorded as provenance.step_change, or pass A's choice as VM_CHOICE"
        else:
            fix = "pass A's choice as VM_CHOICE"
        diff.append(f"step {out['step']} vs A's {src['step']} ({fix})")
    if bool(out["mirror"]) != bool(src["mirror"]):
        diff.append(f"mirror {out['mirror']} vs A's {src['mirror']} (pass A's choice as VM_CHOICE)")
    if diff:
        sys.exit(f"the swapped package differs from package A ({a.postprocess_from}): " + "; ".join(diff) + ". B, P2-a "
                 "and C are package A with only the 3d_fullres_192 member replaced (decision_bar 19:24, clarification "
                 "1, 22:13): same step and mirroring")
    out["provenance"]["package_a"] = {"choice": str(a.postprocess_from), "step": src["step"], "mirror": src["mirror"],
                                      "postprocess_key": src_key}
for m in out["models"]:   # laptop folders are read in place by build_from_choice.sh: check them before any transfer
    if laptop(m["dir"]):
        d, ck = Path(str(m["dir"])), str(m["checkpoint"])
        if "/" in ck or not (nonempty(d / "plans.json") and nonempty(d / "dataset.json")
                             and nonempty(d / f"fold_{m['fold']}" / ck)):
            sys.exit(f"laptop model folder {d} lacks plans.json, dataset.json or fold_{m['fold']}/{ck} (the checkpoint "
                     "must be a file name there); a VM folder is written as /root/vesuvius-work/...")
if a.candidate:
    out["validation_candidate"] = a.candidate
cand = out["validation_candidate"]
pdir = next((p for p in (W / "prob" / cand, W / "prob" / f"vm_{cand}") if p.is_dir()), None)
out["replay_ids"] = list(a.replay_ids)
missing = [i for i in a.replay_ids if pdir is None or not (pdir / f"{i}.npy").exists()]
if missing:
    sys.exit(f"no stored probabilities of {cand} for replay CTs {missing} (looked in prob/{cand}, prob/vm_{cand})")
first = out["models"][0]   # sheet_predict writes <id>.json; fuse_probs copies the FIRST input's (fuse in the order of "models")
bad = []
for i in a.replay_ids:
    meta = pdir / f"{i}.json"
    if not meta.exists():
        if a.step is not None:   # --step: the candidate must be shown to be the step-0.5 prediction
            bad.append(f"{i}: no {meta.name}, so its step 0.5 cannot be checked (--step needs the candidate's .json)")
            continue
        print(f"NOTE: no {meta}: the candidate is not checked against the package for CT {i}", file=sys.stderr)
        continue
    m = json.loads(meta.read_text())
    try:
        mstep = float(m.get("step"))
    except (TypeError, ValueError):
        mstep = None
    if bool(m.get("mirror")) != bool(out["mirror"]) or mstep is None or abs(mstep - float(out["step"])) > 1e-9:
        bad.append(f"{i}: mirror {m.get('mirror')} step {m.get('step')} (package: mirror {out['mirror']} step {out['step']})")
    if Path(str(first["checkpoint"])).name != Path(str(m.get("checkpoint"))).name:
        bad.append(f"{i}: checkpoint {m.get('checkpoint')} (first packaged model: {first['checkpoint']})")
    if rtag(first["dir"]) and rtag(m.get("model")) and rtag(first["dir"]) != rtag(m.get("model")):
        bad.append(f"{i}: model {m.get('model')} (first packaged model: {first['dir']})")
if bad:
    sys.exit(f"candidate {cand} was not predicted like the package" + (" (a several-model package needs the FUSED folder, "
             "first input = first model)" if len(out["models"]) > 1 else "") + ": " + "; ".join(bad))
a.out.write_text(json.dumps(out, indent=2) + "\n")
print(f"wrote {a.out}: candidate {cand} ({pdir}), {len(out['models'])} model(s), mirror {out['mirror']}, step {out['step']}, "
      f"plane_fill {post.get('plane_fill')}, median_iter {post.get('median_iter')}, t_low {post.get('t_low')}, "
      f"replay {' '.join(a.replay_ids)}")
print(f"post-processing: grid {grid}; key {key} (compare with shipped_postprocess.txt of package A for a swapped package)"
      + (f"; from {a.postprocess_from}" if src is not None else f"; from {Path(a.tune_dir) / 'best.json'}"))
