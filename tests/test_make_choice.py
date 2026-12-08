"""tools/final/make_choice.py: merging a frozen inference choice with a separately tuned post-processing; and the
checks that tools/final/build_from_choice.sh and package_kaggle.sh make before anything is staged or built."""
import copy
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from nnunet_comparison.sheet_postprocess import PostConfig

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_choice", REPO / "tools" / "final" / "make_choice.py")
make_choice = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_choice)

D128 = "/models/results-final/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres"
D192 = "/models/results-ft192/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres_192"
SWAP = "/models/results-ft192all/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres_192"
PAIR_44430 = ["2770853879", "2544642863"]


def _setup(tmp_path, monkeypatch, models=None, cand="ens_tta", prob_ids=make_choice.REPLAY_IDS, post_extra=None):
    """A transition_ft.sh choice, a tuning folder with best.json, and stored probabilities under $WORK_DIR/prob."""
    work = tmp_path / "work"
    monkeypatch.setenv("WORK_DIR", str(work))
    models = models or [{"dir": D128, "configuration": "3d_fullres", "fold": "1",
                         "checkpoint": "checkpoint_final.pth", "weight": 0.5},
                        {"dir": D192, "configuration": "3d_fullres_192", "fold": "1",
                         "checkpoint": "checkpoint_final_ema.pth", "weight": 0.5}]
    raw = json.loads(json.dumps(asdict(PostConfig(t_low=0.3, min_size=2000, median_iter=15, lut_plug=True,
                                                  dust_after=2000))))   # as JSON: topo_levels is a list
    choice = work / "logs" / "compare192" / "final_choice.json"
    choice.parent.mkdir(parents=True)
    choice.write_text(json.dumps({"validation_candidate": cand, "models": models, "mirror": True, "step": 0.5,
                                  "postprocess": raw, "postprocess_grid": "v5"}, indent=2))
    tune = work / "post" / f"{cand}_closed_v6"
    tune.mkdir(parents=True)
    best = json.loads(json.dumps(asdict(PostConfig(t_low=0.3, min_size=2000, median_iter=9, lut_plug=True,
                                                   dust_after=2000, plane_fill=True))))
    best.update(post_extra or {})
    (tune / "best.json").write_text(json.dumps(best, indent=2))
    if prob_ids:
        pdir = work / "prob" / cand
        pdir.mkdir(parents=True)
        for i in prob_ids:
            (pdir / f"{i}.npy").write_bytes(b"stored probabilities")
    return work, choice, tune, raw, best


def _ids(role):
    with (REPO / "configs" / "splits" / "split.csv").open(newline="") as f:
        return [r["id"] for r in csv.DictReader(f) if r["role"] == role]


def test_merge_records_provenance(tmp_path, monkeypatch):
    work, choice, tune, raw, best = _setup(tmp_path, monkeypatch)
    out = tmp_path / "p1_choice.json"
    make_choice.main([str(choice), str(tune), str(out)])
    m = json.loads(out.read_text())
    assert m["postprocess"] == best and m["postprocess_grid"] == "v6, hole-filled labels"
    assert m["models"] == json.loads(choice.read_text())["models"]
    assert (m["validation_candidate"], m["mirror"], m["step"]) == ("ens_tta", True, 0.5)
    assert m["replay_ids"] == list(make_choice.REPLAY_IDS)
    p = m["provenance"]
    assert p["vm_choice"] == "$WORK_DIR/logs/compare192/final_choice.json"
    assert p["vm_choice_sha256"] == hashlib.sha256(choice.read_bytes()).hexdigest()
    assert p["tune_best"] == "$WORK_DIR/post/ens_tta_closed_v6/best.json"
    assert p["tune_best_sha256"] == hashlib.sha256((tune / "best.json").read_bytes()).hexdigest()
    assert p["vm_raw_postprocess"] == raw and p["vm_raw_grid"] == "v5" and "swap" not in p
    PostConfig(**m["postprocess"])                       # what build_from_choice.sh loads before staging
    with pytest.raises(SystemExit, match="exists"):      # never overwritten
        make_choice.main([str(choice), str(tune), str(out)])
    # the plane-fill amendment switches one field and says so
    out2 = tmp_path / "p1_choice_nopf.json"
    make_choice.main([str(choice), str(tune), str(out2), "--plane-fill-off"])
    m2 = json.loads(out2.read_text())
    assert m2["postprocess"] == dict(best, plane_fill=False)
    assert m2["postprocess_grid"] == "v6, hole-filled labels (plane_fill off: amendment)"


def test_unknown_postprocess_key_fails(tmp_path, monkeypatch):
    _, choice, tune, _, _ = _setup(tmp_path, monkeypatch, post_extra={"median_iters": 9})
    out = tmp_path / "p1_choice.json"
    with pytest.raises(SystemExit, match="does not load strictly as a PostConfig"):
        make_choice.main([str(choice), str(tune), str(out)])
    assert not out.exists()


def test_swap_needs_candidate_and_scroll_44430_replay(tmp_path, monkeypatch):
    _, choice, tune, _, _ = _setup(tmp_path, monkeypatch, prob_ids=PAIR_44430)
    out = tmp_path / "p1all_choice.json"
    swap = ["--swap-192-dir", SWAP, "--swap-192-fold", "2"]
    with pytest.raises(SystemExit, match="--candidate"):
        make_choice.main([str(choice), str(tune), str(out), *swap, "--replay-ids", *PAIR_44430])
    with pytest.raises(SystemExit, match="scroll-53997"):   # the default pair holds a CT that fold 2 trained on
        make_choice.main([str(choice), str(tune), str(out), *swap, "--candidate", "ens_tta"])
    assert not out.exists()
    # with the swapped package's probabilities and scroll-44430 replay CTs the swap goes through
    pall = tmp_path / "work" / "prob" / "vm_ens_ft192all_tta"
    pall.mkdir(parents=True)
    for i in PAIR_44430:
        (pall / f"{i}.npy").write_bytes(b"stored probabilities")
    m = make_choice.main([str(choice), str(tune), str(out), *swap, "--candidate", "ens_ft192all_tta",
                          "--replay-ids", *PAIR_44430])
    member = [x for x in m["models"] if x["configuration"] == "3d_fullres_192"]
    assert len(member) == 1 and (member[0]["dir"], member[0]["fold"]) == (SWAP, "2")
    assert [x["dir"] for x in m["models"] if x["configuration"] == "3d_fullres"] == [D128]
    assert m["validation_candidate"] == "ens_ft192all_tta" and m["provenance"]["swap"].endswith(f"{SWAP} fold 2")
    assert json.loads(choice.read_text())["models"][1]["dir"] == D192   # the input choice is unchanged
    # a choice without a 3d_fullres_192 member cannot be swapped
    _, c128, t128, _, _ = _setup(tmp_path / "single", monkeypatch, prob_ids=PAIR_44430,
                                 models=[{"dir": D128, "configuration": "3d_fullres", "fold": "1",
                                          "checkpoint": "checkpoint_final.pth", "weight": 1.0}])
    with pytest.raises(SystemExit, match="exactly one 3d_fullres_192 member"):
        make_choice.main([str(c128), str(t128), str(tmp_path / "x.json"), *swap, "--candidate", "ens_tta",
                          "--replay-ids", *PAIR_44430])
    # nor one whose 192^3 checkpoint is an absolute path (the build would load that file, not the swapped folder's)
    _, cabs, tabs, _, _ = _setup(tmp_path / "abs", monkeypatch, prob_ids=PAIR_44430,
                                 models=[{"dir": D192, "configuration": "3d_fullres_192", "fold": "1",
                                          "checkpoint": "/snapshots/ft192_ep250.pth", "weight": 1.0}])
    with pytest.raises(SystemExit, match="absolute path"):
        make_choice.main([str(cabs), str(tabs), str(tmp_path / "x.json"), *swap, "--candidate", "ens_tta",
                          "--replay-ids", *PAIR_44430])
    assert not (tmp_path / "x.json").exists()


def test_replay_ids_are_written_and_checked(tmp_path, monkeypatch):
    _, choice, tune, _, _ = _setup(tmp_path, monkeypatch, prob_ids=PAIR_44430)
    out = tmp_path / "p1_choice.json"
    make_choice.main([str(choice), str(tune), str(out), "--replay-ids", *PAIR_44430])
    assert json.loads(out.read_text())["replay_ids"] == PAIR_44430
    # only validation CTs are replayed: never a training CT or a sealed one, never the same CT twice
    for bad in (_ids("train")[0], _ids("sealed_44430")[0]):
        with pytest.raises(SystemExit, match="not a validation CT"):
            make_choice.main([str(choice), str(tune), str(tmp_path / "bad.json"), "--replay-ids", bad, PAIR_44430[1]])
    with pytest.raises(SystemExit, match="two different CTs"):
        make_choice.main([str(choice), str(tune), str(tmp_path / "bad.json"), "--replay-ids", *[PAIR_44430[1]] * 2])
    assert not (tmp_path / "bad.json").exists()


def test_missing_probabilities_fail(tmp_path, monkeypatch):
    work, choice, tune, _, _ = _setup(tmp_path, monkeypatch, prob_ids=())
    out = tmp_path / "p1_choice.json"
    with pytest.raises(SystemExit, match="no stored probabilities of ens_tta"):
        make_choice.main([str(choice), str(tune), str(out)])
    # one of the two replay CTs missing (or empty) is a failure too
    pdir = work / "prob" / "vm_ens_tta"
    pdir.mkdir(parents=True)
    (pdir / "3978531923.npy").write_bytes(b"stored probabilities")
    (pdir / "2544642863.npy").write_bytes(b"")
    with pytest.raises(SystemExit, match=r"\['2544642863'\]"):
        make_choice.main([str(choice), str(tune), str(out)])
    assert not out.exists()
    (pdir / "2544642863.npy").write_bytes(b"stored probabilities")   # the vm_<candidate> folder counts
    make_choice.main([str(choice), str(tune), str(out)])
    assert out.exists()


def test_merged_choice_needs_remerge(tmp_path, monkeypatch):
    work, choice, tune, raw, best = _setup(tmp_path, monkeypatch, prob_ids=(*make_choice.REPLAY_IDS, PAIR_44430[0]))
    merged = work / "kaggle" / "choice-p1.json"            # the folder does not exist yet: it is created
    make_choice.main([str(choice), str(tune), str(merged), "--replay-ids", *PAIR_44430])
    m = json.loads(merged.read_text())
    again = work / "kaggle" / "choice-p1-nopf.json"
    with pytest.raises(SystemExit, match="already a merged choice"):
        make_choice.main([str(merged), str(tune), str(again), "--plane-fill-off"])
    assert not again.exists()
    r = make_choice.main([str(merged), str(tune), str(again), "--plane-fill-off", "--remerge"])
    p = r["provenance"]
    # the chain still leads to transition_ft.sh's choice and its raw post-processing
    assert p["vm_choice"] == "$WORK_DIR/logs/compare192/final_choice.json"
    assert p["vm_choice_sha256"] == hashlib.sha256(choice.read_bytes()).hexdigest()
    assert p["vm_raw_postprocess"] == raw and p["vm_raw_grid"] == "v5"
    assert p["tune_best"] == "$WORK_DIR/post/ens_tta_closed_v6/best.json"
    rf = p["remerged_from"]
    assert rf["choice"] == "$WORK_DIR/kaggle/choice-p1.json"
    assert rf["choice_sha256"] == hashlib.sha256(merged.read_bytes()).hexdigest()
    assert rf["postprocess"] == best and rf["postprocess_grid"] == "v6, hole-filled labels"
    assert rf["provenance"] == m["provenance"]
    assert r["postprocess"] == dict(best, plane_fill=False)
    assert r["replay_ids"] == PAIR_44430                   # kept from the merged input
    assert json.loads(again.read_text()) == r
    # a damaged provenance is refused, with or without --remerge
    for bad in (None, {}):
        broken = tmp_path / "broken.json"
        broken.write_text(json.dumps(dict(m, provenance=bad)))
        with pytest.raises(SystemExit, match="empty provenance"):
            make_choice.main([str(broken), str(tune), str(tmp_path / "x.json"), "--remerge"])
    assert not (tmp_path / "x.json").exists()


def test_remerge_of_a_swapped_choice_keeps_its_rules(tmp_path, monkeypatch):
    work, choice, tune, _, _ = _setup(tmp_path, monkeypatch, prob_ids=PAIR_44430)
    pall = work / "prob" / "vm_ens_ft192all_tta"
    pall.mkdir(parents=True)
    for i in PAIR_44430:
        (pall / f"{i}.npy").write_bytes(b"stored probabilities")
    b = work / "kaggle" / "choice-p1all.json"
    make_choice.main([str(choice), str(tune), str(b), "--swap-192-dir", SWAP, "--candidate", "ens_ft192all_tta",
                      "--replay-ids", *PAIR_44430])
    # the swapped member trained on the scroll-53997 CTs: a re-merge may not replay them either
    with pytest.raises(SystemExit, match="scroll-53997"):
        make_choice.main([str(b), str(tune), str(tmp_path / "x.json"), "--remerge",
                          "--replay-ids", *make_choice.REPLAY_IDS])
    assert not (tmp_path / "x.json").exists()
    r = make_choice.main([str(b), str(tune), str(tmp_path / "b2.json"), "--remerge", "--plane-fill-off"])
    assert r["replay_ids"] == PAIR_44430 and r["validation_candidate"] == "ens_ft192all_tta"
    assert r["provenance"]["swap"].endswith(f"{SWAP} fold 2")
    assert [x["dir"] for x in r["models"] if x["configuration"] == "3d_fullres_192"] == [SWAP]


def test_paths_outside_work_dir_stay_absolute_with_a_note(tmp_path, monkeypatch, capsys):
    _, choice, tune, _, _ = _setup(tmp_path, monkeypatch)
    make_choice.main([str(choice), str(tune), str(tmp_path / "inside.json")])
    assert "NOTE" not in capsys.readouterr().err           # inputs inside $WORK_DIR: written as $WORK_DIR/...
    elsewhere = tmp_path / "elsewhere" / "final_choice.json"
    elsewhere.parent.mkdir()
    shutil.copy2(choice, elsewhere)
    m = make_choice.main([str(elsewhere), str(tune), str(tmp_path / "outside.json")])
    assert m["provenance"]["vm_choice"] == str(elsewhere.resolve())   # kept, so the input stays traceable
    assert m["provenance"]["tune_best"] == "$WORK_DIR/post/ens_tta_closed_v6/best.json"
    err = capsys.readouterr().err
    assert f"NOTE: provenance vm_choice is outside $WORK_DIR and stays absolute: {elsewhere.resolve()}" in err
    assert "tune_best" not in err


# --- the packaging scripts, run on an isolated copy: no .env can reach it, the work folder is scratch, and
# --- nothing is built, bound or replayed (see _scripts)
SCRIPTS = ("tools/env.sh", "tools/final/build_from_choice.sh", "tools/final/package_kaggle.sh",
           "configs/splits/split.csv", "configs/postprocess/m7_med15_lut_d2k.json")
OWNER_SENTINEL = "package_kaggle.sh: set KAGGLE_OWNER in .env"


def _scripts(tmp_path, owner=""):
    """A copy of the packaging scripts and a scratch work folder (tmp_path/work, as in _setup) whose manifest lists
    the 22 validation CTs but whose train_images folder is empty. KAGGLE_OWNER="" makes package_kaggle.sh stop at
    once; with an owner, the empty image folder stops it after the replay-id checks and before the build."""
    repo, work = tmp_path / "repo", tmp_path / "work"
    for rel in SCRIPTS:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, repo / rel)
    (repo / "nnunet_comparison").symlink_to(REPO / "nnunet_comparison", target_is_directory=True)
    (work / "data" / "train_images").mkdir(parents=True, exist_ok=True)
    with (REPO / "configs" / "splits" / "split.csv").open(newline="") as f:
        val = [r for r in csv.DictReader(f) if r["role"].startswith("val_")]
    manifest = work / "val_manifest.csv"
    manifest.write_text("id,scroll_id,split,image,label\n"
                        + "".join(f"{r['id']},{r['scroll_id']},val,{r['id']}.tif,{r['id']}.tif\n" for r in val))
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path), "LANG": "C.UTF-8",
           "WORK_DIR": str(work), "DATA_DIR": str(work / "data"), "VAL_MANIFEST": str(manifest),
           "MPY": sys.executable, "KAGGLE_OWNER": owner}
    return repo, work, env


def _run(cmd, env, **extra):
    r = subprocess.run(cmd, env=dict(env, **extra), capture_output=True, text=True, timeout=120)
    return r.returncode, r.stdout + r.stderr


def test_package_kaggle_refuses_sealed_and_unlisted_replay_ids(tmp_path):
    repo, work, env = _scripts(tmp_path, owner="test-owner")
    cmd = ["bash", str(repo / "tools" / "final" / "package_kaggle.sh"), "t",
           str(repo / "configs" / "postprocess" / "m7_med15_lut_d2k.json"), "/results/m:1:checkpoint_final.pth:1.0"]
    sealed, train = _ids("sealed_44430")[0], _ids("train")[0]
    for ids, msg in (((sealed, PAIR_44430[1]), "is a sealed CT"), ((PAIR_44430[1], sealed), "is a sealed CT"),
                     ((train, PAIR_44430[1]), "is not in the validation manifest"),
                     (("123", PAIR_44430[1]), "is not in the validation manifest"),
                     ((PAIR_44430[1], PAIR_44430[1]), "named twice"), (("12x",), "is not a CT id")):
        code, log = _run(cmd, env, REPLAY_IDS=" ".join(ids))
        assert code == 1 and msg in log and "no image" not in log, (ids, log)
    # a validation manifest that wrongly lists a sealed or a training CT does not let it through
    bad = work / "bad_manifest.csv"
    bad.write_text(Path(env["VAL_MANIFEST"]).read_text()
                   + f"{sealed},44430,test,x.tif,y.tif\n{train},34117,train,x.tif,y.tif\n")
    code, log = _run(cmd, env, REPLAY_IDS=f"{PAIR_44430[1]} {sealed}", VAL_MANIFEST=str(bad))
    assert code == 1 and "is a sealed CT" in log, log
    code, log = _run(cmd, env, REPLAY_IDS=f"{train} {PAIR_44430[1]}", VAL_MANIFEST=str(bad))
    assert code == 1 and "is not a validation CT of configs/splits/split.csv" in log, log
    code, log = _run(cmd, env, REPLAY_IDS="1 2", VAL_MANIFEST=str(work / "none.csv"))
    assert code == 1 and "no validation manifest" in log, log
    # validation CTs pass every id check and stop at the empty image folder, before the build
    code, log = _run(cmd, env, REPLAY_IDS=" ".join(PAIR_44430))
    assert code == 1 and f"no image {work}/data/train_images/{PAIR_44430[0]}.tif" in log, log
    assert not (work / "kaggle").exists()


def test_build_refuses_bad_choices_before_staging(tmp_path, monkeypatch):
    models = []
    for name, cfg, ck in (("r128", "3d_fullres", "checkpoint_final.pth"),
                          ("r192", "3d_fullres_192", "checkpoint_final_ema.pth")):
        d = tmp_path / "models" / name / f"nnUNetTrainerSheetSSL__SheetPlans__{cfg}"
        (d / "fold_1").mkdir(parents=True)
        for f in ("plans.json", "dataset.json", f"fold_1/{ck}"):
            (d / f).write_text("{}")
        models.append({"dir": str(d), "configuration": cfg, "fold": "1", "checkpoint": ck, "weight": 0.5})
    snap = tmp_path / "snapshots" / "ft192_ep250.pth"
    snap.parent.mkdir()
    snap.write_bytes(b"weights")
    work, choice, tune, _, _ = _setup(tmp_path, monkeypatch, models=models)
    merged = tmp_path / "merged.json"
    make_choice.main([str(choice), str(tune), str(merged)])
    repo, _, env = _scripts(tmp_path)
    build = str(repo / "tools" / "final" / "build_from_choice.sh")
    code, log = _run(["bash", build, str(merged), "ok"], env)
    assert code == 1 and OWNER_SENTINEL in log and "FAIL" not in log, log   # every check before staging passed
    m = json.loads(merged.read_text())

    def variant(name, change):
        d = copy.deepcopy(m)
        change(d)
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(d, indent=2))
        return str(p)

    carry = "a merged choice must carry its post-processing"
    cases = [(variant("prov_null", lambda d: d.update(provenance=None)), "has no provenance"),
             (variant("prov_empty", lambda d: d.update(provenance={})), "has no provenance"),
             (variant("post_null", lambda d: d.update(postprocess=None)), carry),
             (variant("post_missing", lambda d: d.pop("postprocess")), carry),
             (variant("no_models", lambda d: d.update(models=[])), "FAIL: the choice has no models"),
             (variant("snapshot_without_folder",
                      lambda d: d["models"][1].update(dir=str(tmp_path / "gone"), checkpoint=str(snap))),
              f"{tmp_path / 'gone'}/plans.json is missing or empty"),
             (variant("missing_checkpoint", lambda d: d["models"][0].update(checkpoint="checkpoint_best.pth")),
              "checkpoint_best.pth is missing or empty")]
    for k, (path, msg) in enumerate(cases):
        code, log = _run(["bash", build, path, f"bad{k}"], env)
        assert code == 1 and msg in log and OWNER_SENTINEL not in log, (path, log)
    assert not list((work / "kaggle").glob("models-*"))   # nothing was staged
    # on purpose: an unmerged choice with ALLOW_UNMERGED=1 still reaches the packaging step
    code, log = _run(["bash", build, cases[0][0], "unmerged"], env, ALLOW_UNMERGED="1")
    assert code == 1 and "WARN: packaging a choice without provenance" in log and OWNER_SENTINEL in log, log
