"""Tests of the ext106 kit on synthetic data (no VM, no GPU, no organizer or sealed data, no score.lock).

Run (from anywhere; EXT106_KIT selects a candidate copy of the kit, default: the folder above this file):
    PYTHONDONTWRITEBYTECODE=1 ~/vesuvius-work/venv/bin/python -B -m pytest -q -p no:cacheprovider --basetemp <scratch folder> \
        tests/test_ext106_kit.py
Every subprocess runs with PYTHONDONTWRITEBYTECODE=1 (set below): nothing writes bytecode, in particular not into the
project folder on F: (the laptop scorer and the stage tool are read from there).
The end-to-end tests run the real driver and VM runner against a local sandbox (EXT106_SANDBOX): a fake ssh that runs
commands locally, a replay stand-in that writes masks = image > 100, an nvidia-smi stand-in, 106 tiny synthetic
"organizer" volumes and 2 tiny synthetic validation CTs, and the real official scorer (laptop metric venv) on them.
"""
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"         # inherited by every subprocess of these tests
sys.dont_write_bytecode = True                       # and nothing cached by the modules loaded here
KIT = Path(os.environ.get("EXT106_KIT") or Path(__file__).resolve().parents[1])
FR = Path.home() / "vesuvius-work" / "final-repo"
FPROJ = Path("<project-drive>")
MPY = FPROJ / "work" / "metric" / "venv" / "bin" / "python"      # the metric venv (VM: /root/vesuvius-work/metric/venv)
TVENV = Path.home() / "vesuvius-work" / "venv"                       # numpy/tifffile/scipy (VM: /root/vesuvius-work/venv)
HELPER = KIT / "ext106_helper.py"
DRIVER = KIT / "ext106.sh"
BOOT = Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def helper(*args, py=None, env=None, stdin_script=False, check=False):
    """Run the helper like the kit does: the metric venv for VM stages, python3 with the file on stdin for `state`."""
    if stdin_script:
        cmd = ["python3", "-B", "-", *map(str, args)]
        with open(HELPER, "rb") as f:
            r = subprocess.run(cmd, stdin=f, capture_output=True, text=True, env=env)
    else:
        r = subprocess.run([str(py or MPY), "-B", str(HELPER), *map(str, args)], capture_output=True, text=True,
                           env=env)
    if check:
        assert r.returncode == 0, r.stdout + r.stderr
    return r


def load_helper():
    spec = importlib.util.spec_from_file_location("ext106_helper", HELPER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write(p, text=""):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def backdate(folder, seconds):
    t = time.time() - seconds
    for root, dirs, files in os.walk(folder):
        for n in files + dirs:
            os.utime(os.path.join(root, n), (t, t), follow_symlinks=False)
    os.utime(folder, (t, t))


def stat_fields(pid):
    data = Path(f"/proc/{pid}/stat").read_text()
    rest = data[data.rindex(")") + 2:].split()
    return rest[19], rest[3]          # start time, session


def finished_pid():
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


# ------------------------------------------------------------------------------------------- D1: checksums and pull
def make_run_tree(run):
    files = ["meta.json", "PID", "record.json", "SUMMARY.txt", "scores.csv", "timing.tsv", "kit/ext106_vm.sh",
             "kit/metric_root/scrollsurf/evaluate.py", "kit/metric_root/.cache/metric/junk", "kit/__pycache__/a.pyc",
             "out/submission.zip", "out/inference.json", "out/masks/tmpabc.tif", "masks/a.tif", "masks/b.tif",
             "labels-closed/a_lab.tif", "labels-closed/manifest.csv", "labels-u8/b_lab.tif",
             "score/raw/metric-0/scores.json", "score/raw/metric-0/evaluate.log", "score/raw/metric-0/tmp/x",
             "score/score-cache/k.json", "manifests/raw.csv", ".replay_done", "code/stage_private_sheet.py",
             "gpu_samples.txt", "data_verify.txt"]
    for i, rel in enumerate(files):
        write(run / rel, f"content {i} of {rel}\n")
    write(run / "STATUS", "running seal\n")
    write(run / "run.log", "== 10:00:00Z running seal\n")
    (run / "in" / "comp" / "test_images").mkdir(parents=True)
    os.symlink("/etc/hostname", run / "in" / "comp" / "test_images" / "a.tif")
    os.symlink("/usr", run / "score" / "raw" / "metric-0" / "venv", target_is_directory=True)
    os.symlink(run / "score" / "score-cache", run / "score" / "raw" / "metric-0" / "score-cache", target_is_directory=True)
    os.symlink(run / "masks" / "a.tif", run / "linked.tif")


def listed(path):
    return sorted(ln.split("  ", 1)[1] for ln in Path(path).read_text().splitlines())


def test_seal_verifies_on_vm_side_and_after_the_pull(tmp_path):
    run, copy = tmp_path / "run", tmp_path / "copy"
    make_run_tree(run)
    r = helper("seal", "--run", run, check=True)
    assert "RESULTS.sha256 lists" in r.stdout
    # STATUS and run.log change after the seal; the lists must still verify
    write(run / "STATUS", "complete\n")
    with open(run / "run.log", "a") as f:
        f.write("== 10:00:05Z complete\n")
    for lst in ("RESULTS.sha256", "RESULTS_vm_only.sha256"):
        v = subprocess.run(["sha256sum", "--quiet", "-c", lst], cwd=run, capture_output=True, text=True)
        assert v.returncode == 0, v.stdout + v.stderr
    res, vm = listed(run / "RESULTS.sha256"), listed(run / "RESULTS_vm_only.sha256")
    assert vm == ["labels-closed/a_lab.tif", "labels-u8/b_lab.tif", "masks/a.tif", "masks/b.tif"]
    for name in ("STATUS", "run.log", "RESULTS.sha256", ".replay_done", "linked.tif"):
        assert name not in res
    assert "RESULTS_vm_only.sha256" in res and "kit/ext106_vm.sh" in res and "out/submission.zip" in res
    assert "PID" in res and "score/score-cache/k.json" in res and "labels-closed/manifest.csv" in res
    assert not [p for p in res if p.startswith(("/", "in/", "masks/", "labels-u8/")) or "/tmp/" in p
                or ".cache" in p or "__pycache__" in p or "out/masks" in p]
    # the laptop pull with the helper's own exclusions (as ext106.sh runs it), then sha256sum -c on the copy
    excl = subprocess.run(["python3", str(HELPER), "pull-excludes"], capture_output=True, text=True, check=True).stdout.split()
    p = subprocess.run(["rsync", "-rt", *excl, f"{run}/", f"{copy}/"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    v = subprocess.run(["sha256sum", "--quiet", "-c", "RESULTS.sha256"], cwd=copy, capture_output=True, text=True)
    assert v.returncode == 0, v.stdout + v.stderr
    for rel in vm + ["in", "kit/__pycache__", "kit/metric_root/.cache", "score/raw/metric-0/tmp"]:
        assert not (copy / rel).exists(), rel
    assert subprocess.run(["sha256sum", "--quiet", "-c", "RESULTS_vm_only.sha256"], cwd=copy,
                          capture_output=True).returncode != 0      # those files stay on the VM, as documented


def test_seal_fails_when_a_listed_file_changes(tmp_path):
    run = tmp_path / "run"
    make_run_tree(run)
    helper("seal", "--run", run, check=True)
    write(run / "record.json", "changed\n")
    assert subprocess.run(["sha256sum", "--quiet", "-c", "RESULTS.sha256"], cwd=run, capture_output=True).returncode != 0


# ------------------------------------------------------------------------------------- D2/D4: liveness and progress
def state(run, *extra):
    r = helper("state", "--run", run, *extra, stdin_script=True, check=True)
    lines = r.stdout.split("\n")
    return lines[0], lines[1], lines[2]


def test_state_alive_gone_session_and_boot(tmp_path):
    run = tmp_path / "r"
    write(run / "STATUS", "running replay\n")
    assert state(run)[2].startswith("nopid")
    p = subprocess.Popen(["sleep", "3"], start_new_session=True)          # stands in for a live runner (own session)
    start, sid = stat_fields(p.pid)
    write(run / "PID", f"{p.pid} {BOOT} {start} {sid}\n")
    assert state(run)[2].startswith("alive")
    write(run / "PID", f"{finished_pid()} {BOOT} 1 {sid}\n")                # runner gone, its session still has a process
    s = state(run)[2]
    assert s.startswith("alive") and "session" in s
    write(run / "PID", f"{p.pid} {BOOT} {int(start) + 1} {sid}\n")          # same pid, other start time: a reused pid
    assert state(run)[2].startswith("gone")                                 # (an unrelated session leader)
    write(run / "PID", f"{p.pid} not-this-boot {start} {sid}\n")
    assert state(run)[2].startswith("gone") and "earlier boot" in state(run)[2]
    p.wait()
    write(run / "PID", f"{p.pid} {BOOT} {start} {sid}\n")
    assert state(run)[2].startswith("gone")


def test_state_marks_a_dead_run_failed_only_after_the_quiet_period(tmp_path):
    run = tmp_path / "r"
    write(run / "STATUS", "running score-raw\n")
    write(run / "run.log", "== 10:00:00Z running score-raw\n")
    write(run / "PID", f"{finished_pid()} {BOOT} 1 999999999\n")
    st, _, lv = state(run, "--dead-after", "600", "--mark-dead")
    assert st == "running score-raw" and lv.startswith("gone")             # recent change: not yet
    backdate(run, 3600)
    st, prog, lv = state(run, "--dead-after", "600", "--mark-dead")
    assert st.startswith("failed score-raw: VM process gone") and prog == ""
    assert (run / "STATUS").read_text().startswith("failed score-raw: VM process gone")
    assert "VM process gone" in (run / "run.log").read_text()
    write(run / "STATUS", "complete\n")
    backdate(run, 3600)
    assert state(run, "--dead-after", "600", "--mark-dead")[0] == "complete"   # a complete run is never touched
    run2 = tmp_path / "never-started"
    run2.mkdir()
    backdate(run2, 3600)
    assert state(run2, "--dead-after", "600", "--mark-dead")[0].startswith("failed start: VM process gone (no PID file")
    assert state(tmp_path / "nothing")[0] == "missing"


def test_state_progress_ignores_temporary_masks_and_counts_scored_volumes(tmp_path):
    run = tmp_path / "r"
    write(run / "STATUS", "running replay\n")
    write(run / "in" / "comp" / "test.csv", "id\na\nb\nc\n")
    for n in ("a.tif", "b.tif", "tmpk2j3.tif"):
        write(run / "out" / "masks" / n, "x")
    assert state(run)[1] == "masks written: 2/3"
    shutil.rmtree(run / "out" / "masks")
    write(run / "STATUS", "running score-closed\n")
    write(run / "score" / "closed" / "metric-0" / "evaluate.log", "a: 0.512345 (computed)\nb: 0.700001 (cached)\n")
    write(run / "score" / "closed" / "metric-1" / "evaluate.log", "Traceback\n")
    assert state(run)[1] == "volumes scored (closed): 2/3"


def test_sampler_stops_when_its_runner_is_gone(tmp_path):
    """The VM runner's GPU sampler checks that its parent is still the runner (the same line as in ext106_vm.sh)."""
    line = '[ "$(statf "$me" | cut -d\' \' -f2)" = "$main" ] || break'
    text = (KIT / "ext106_vm.sh").read_text()
    assert line in text and "( me=$BASHPID; n=0;" in text
    out = tmp_path / "out.txt"
    script = ("statf() { sed 's/^.*) //' \"/proc/$1/stat\" 2>/dev/null; }; main=$$; "
              f"( me=$BASHPID; n=0; while [ $n -lt 100 ]; do {line}; sleep 0.1; n=$((n+1)); done; echo stopped:$n > {out} ) & "
              "sleep 1; exit 0")
    subprocess.run(["bash", "-c", script], check=True)
    for _ in range(50):
        if out.exists():
            break
        time.sleep(0.1)
    n = int(out.read_text().strip().split(":")[1])
    assert 5 <= n <= 20                                               # sampled while the parent lived, stopped soon after


def test_exit_trap_marks_unfinished_runs_and_keeps_reasons(tmp_path):
    text = (KIT / "ext106_vm.sh").read_text().splitlines()
    block = [ln for ln in text if ln.startswith(("status() {", "fail() {", "on_exit() {", "trap on_exit EXIT"))]
    assert len(block) == 4
    for case, body, want in (("signal", "S=replay; status 'running replay'; exit 143", "failed replay: terminated (exit 143)"),
                             ("fail", "S=data; fail 'no data'", "failed data: no data"),
                             ("complete", "S=seal; status complete", "complete")):
        run = tmp_path / case
        run.mkdir()
        script = f"run={run}\n" + "\n".join(block) + "\n" + body + "\n"
        subprocess.run(["bash", "-c", script], capture_output=True)
        assert (run / "STATUS").read_text().strip() == want, case


# --------------------------------------------------------------------------------------- D9: preflight and memory
GEN_LABELS = r"""
import sys, numpy as np, tifffile
d = sys.argv[1]
img = np.full((16, 16, 16), 30, np.uint8)
lab = np.zeros((16, 16, 16), np.uint8); lab[8] = 1; lab[:2, :2, :2] = 2
tifffile.imwrite(f"{d}/img.tif", img, compression="zlib")
tifffile.imwrite(f"{d}/ok.tif", lab, compression="lzw")
tifffile.imwrite(f"{d}/u16.tif", lab.astype(np.uint16), compression="zlib")
tifffile.imwrite(f"{d}/lerc.tif", lab, compression="lerc")            # a codec the scorer's reader (PIL) cannot decode
bad = lab.copy(); bad[0, 0, 0] = 3
tifffile.imwrite(f"{d}/val3.tif", bad, compression="zlib")
tifffile.imwrite(f"{d}/shape.tif", lab[:15], compression="zlib")
"""


def test_preflight_converts_unreadable_or_wide_labels_and_rejects_bad_ones(tmp_path):
    d = tmp_path / "v"
    d.mkdir()
    subprocess.run([str(MPY), "-c", GEN_LABELS, str(d)], check=True)
    env = dict(os.environ, PYTHONPATH=str(FR))
    rows = ["id,scroll_id,image,label"] + [f"{n},s,{d}/img.tif,{d}/{n}.tif" for n in ("ok", "u16", "lerc", "val3", "shape")]
    write(tmp_path / "plan.csv", "\n".join(rows) + "\n")
    run = tmp_path / "run"
    r = helper("preflight", "--plan", tmp_path / "plan.csv", "--out", run, env=env)
    assert r.returncode == 1, r.stdout + r.stderr
    pf = json.loads((run / "preflight.json").read_text())
    assert pf["failed"] == ["val3", "shape"] and pf["converted"] == ["u16", "lerc"]
    by = {e["id"]: e for e in pf["volumes"]}
    assert "scorer reader failed" in by["lerc"]["conversion_reason"] and "dtype uint16" in by["u16"]["conversion_reason"]
    check = (f"import sys; sys.path.insert(0, {str(FR)!r}); import numpy as np; from scrollsurf.data import read_volume\n"
             f"a = read_volume({str(d / 'ok.tif')!r})\n"
             "for n in ('u16', 'lerc'):\n"
             f"    b = read_volume({str(run)!r} + '/labels-u8/' + n + '_lab.tif')\n"
             "    assert b.dtype == np.uint8 and np.array_equal(a, b), n\n"
             "print('copies identical')")
    assert "copies identical" in subprocess.run([str(MPY), "-c", check], capture_output=True, text=True, check=True).stdout
    man = (run / "manifests" / "raw.csv").read_text()
    assert f"{run}/labels-u8/lerc_lab.tif" in man and f"{d}/ok.tif" in man


def test_preflight_memory_check_and_eta(tmp_path):
    d = tmp_path / "v"
    d.mkdir()
    subprocess.run([str(MPY), "-c", GEN_LABELS, str(d)], check=True)
    write(tmp_path / "plan.csv", "id,scroll_id,image,label\n" + "".join(f"v{k},s,{d}/img.tif,{d}/ok.tif\n" for k in range(5)))
    write(tmp_path / "meminfo", "MemTotal: 1000 kB\nMemAvailable: 64 kB\n")      # 64 KiB: one 16^3 scorer (680 kB) does not fit
    stage = write(tmp_path / "stage.json", json.dumps({"recipe_summary": {"mirror": True, "models": [{}, {}]}}))
    env = dict(os.environ, PYTHONPATH=str(FR))
    run = tmp_path / "run"
    r = helper("preflight", "--plan", tmp_path / "plan.csv", "--out", run, "--stage-json", stage, "--workers", "4",
               "--meminfo", tmp_path / "meminfo", env=env)
    assert r.returncode == 0 and "NOT ENOUGH MEMORY" in r.stdout, r.stdout + r.stderr
    pf = json.loads((run / "preflight.json").read_text())
    assert pf["memory"]["fits"] is False and pf["memory"]["use"] == 1
    assert pf["eta"]["source"].endswith("x 16 (2 model(s), mirror True)")
    w = helper("workers", "--preflight", run / "preflight.json", "--requested", 4, "--out", tmp_path / "w.json",
               "--meminfo", tmp_path / "meminfo")
    assert w.returncode == 1 and "not started" in w.stderr


def test_worker_cap_arithmetic(tmp_path):
    pf = {"volumes": [{"id": f"v{k}", "label_shape": [320, 320, 320]} for k in range(10)]}
    write(tmp_path / "pf.json", json.dumps(pf))
    gib = 2 ** 30
    for avail_gib, requested, want, rc in ((66, 6, 6, 0), (20, 6, 2, 0), (6, 6, 1, 0), (5, 6, 1, 1)):
        write(tmp_path / "mi", f"MemAvailable: {avail_gib * gib // 1024} kB\n")
        r = helper("workers", "--preflight", tmp_path / "pf.json", "--requested", requested, "--out", tmp_path / "w.json",
                   "--meminfo", tmp_path / "mi")
        assert r.returncode == rc, (avail_gib, r.stdout, r.stderr)
        plan = json.loads((tmp_path / "w.json").read_text())
        assert plan["memory_cap"] == int(0.7 * (avail_gib * gib // 1024 * 1024) // (170 * 320 ** 3)) and plan["use"] == want
        if rc == 0:
            assert r.stdout.strip() == str(want)


def test_eta_matches_the_earlier_estimate_arithmetic():
    h = load_helper()
    v = [320 ** 3] * 106
    e = h.eta(v, 4, h.RATES_DEFAULT)
    assert e["replay_min"] == 44.2 and e["scoring_min_two_label_versions"] == 70.7      # the builder's 44.2 / 70.7
    assert h.makespan([3, 1, 1, 1], 2) == 4 and h.makespan([5], 6) == 5 and h.makespan([], 4) == 0


def test_finalize_writes_record_summary_and_estimate_but_no_checksums(tmp_path):
    run = tmp_path / "run"
    shapes = {"a": [320, 320, 320], "b": [256, 256, 256]}
    write(run / "meta.json", json.dumps({"label": "x", "mode": "test", "attempt": 1, "started_utc": "T0", "workers_for_106": 4}))
    write(run / "stage.json", json.dumps({"stage": "S", "archive_sha256": "A", "notebook_title": "# t",
                                          "recipe_summary": {"mirror": False, "models": [{}]}}))
    write(run / "preflight.json", json.dumps({"volumes": [{"id": k, "label_shape": s} for k, s in shapes.items()],
                                              "failed": [], "converted": []}))
    write(run / "out" / "inference.json", json.dumps({"cases": 2, "mirror_cases": 0, "empty_fallbacks": 0, "seconds": 36.3,
        "volumes": [{"id": "a", "shape": shapes["a"], "seconds": 24.8}, {"id": "b", "shape": shapes["b"], "seconds": 11.5}]}))
    write(run / "timing.tsv", "setup\t0\npackage\t1\ndata\t0\npreflight\t2\ninputs\t0\nreplay\t59\nmasks\t0\nclosed-labels\t3\n"
                              "score-raw\t80\nscore-closed\t76\n")
    write(run / "manifests" / "raw.csv", "id,scroll_id,split,image,label\na,s,val,i,l\nb,s,val,i,l\n")
    for lab in ("raw", "closed"):
        per = [{"id": k, "composite": 0.5, "toposcore": 0.1, "surface_dice": 0.7, "voi_score": 0.5,
                "elapsed_seconds": 78.54 if k == "a" else 40.0} for k in shapes]
        write(run / f"scores_{lab}.json", json.dumps({"resources_sha256": "r", "adapter_sha256": "d",
              "native_extension_sha256": "n", "parameters": {}, "means": per[0], "number_of_volumes": 2, "per_volume": per}))
        write(run / f"workers_{lab}.json", json.dumps({"use": 2, "requested": 4}))
    helper("finalize", "--run", run, check=True)
    rec = json.loads((run / "record.json").read_text())
    est = rec["estimate_106"]
    assert est["replay_min"] == 44.2 and est["scoring_min_two_label_versions"] == 70.7 and est["workers"] == 4
    assert est["other_stages_min"] == round((1 + 5 / (320 ** 3 + 256 ** 3) * 106 * 320 ** 3) / 60, 1)
    assert "replay_min_if_mirror_x8" in est and rec["rates_measured"]["scorers_in_parallel"] == 2
    summary = (run / "SUMMARY.txt").read_text()
    assert "the notebook process network-denied" in summary and "sha256sum -c RESULTS.sha256" in summary
    assert "2 scorer process(es) instead of 4" in summary
    assert not (run / "RESULTS.sha256").exists()
    # written before the seal: the record does not claim completion; STATUS is the authority
    assert rec["status"].startswith("finalized") and "complete only if STATUS says complete" in rec["status"]
    assert "the run is complete only if STATUS says complete" in summary


def test_driver_pulls_with_the_helper_exclusions():
    text = DRIVER.read_text()
    assert '"$K/ext106_helper.py" pull-excludes' in text and '"${excl[@]}"' in text
    assert "python3 -B $run/kit/ext106_helper.py pull-excludes" in text      # the run's own kit first
    h = load_helper()
    assert all(h.classify(p) != "results" for p in ("in/a", "masks/a.tif", "labels-u8/a", "labels-closed/a.tif", "x/tmp/y",
                                                    "kit/.cache/z", "STATUS", "run.log", "out/masks/tmp1.tif"))


def test_gpu_peaks(tmp_path):
    write(tmp_path / "s.txt", "100 500 | 7:400:other\n102 900 | 7:400:other 9:350:ours 11:[N/A]:ours\n104 [N/A] |\n")
    helper("gpu", "--samples", tmp_path / "s.txt", "--out", tmp_path / "g.json", check=True)
    g = json.loads((tmp_path / "g.json").read_text())
    assert g == {"samples": 3, "peak_replay_mib": 350, "peak_gpu_total_mib": 900, "gpu_used_at_start_mib": 500}


# ------------------------------------------------------------------------------------------ end-to-end in a sandbox
REPLAY_STUB = r'''#!/usr/bin/env python3
"""Test stand-in for stage_private_sheet.py replay: masks = image > 100, written like the real inference (tmp*.tif, then
renamed), zipped into OUTPUT/submission.zip with inference.json; OUTPUT/masks removed at the end."""
import argparse, json, os, sys, tempfile, time, zipfile
from pathlib import Path
import numpy as np, tifffile
ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="action"); r = sub.add_parser("replay")
for o in ("--out", "--input", "--output"):
    r.add_argument(o)
r.add_argument("--no-install", action="store_true")
a = ap.parse_args()
stage, inp, out = Path(a.out), Path(a.input), Path(a.output)
Path(os.environ["EXT106_TEST_SB"], "replay.pid").write_text(str(os.getpid()))
if (stage / "FAIL_REPLAY").exists():
    sys.exit("replay stand-in: told to fail")
ids = [x.strip() for x in (inp / "comp" / "test.csv").read_text().splitlines()[1:] if x.strip()]
masks = out / "masks"; masks.mkdir(parents=True, exist_ok=True)
vols = []
for i in ids:
    t = time.monotonic()
    m = (tifffile.imread(inp / "comp" / "test_images" / f"{i}.tif") > 100).astype(np.uint8)
    fd, tmp = tempfile.mkstemp(dir=masks, suffix=".tif"); os.close(fd)
    tifffile.imwrite(tmp, m, compression="zlib"); os.replace(tmp, masks / f"{i}.tif")
    time.sleep(float(os.environ.get("EXT106_TEST_REPLAY_SLEEP", "0")))
    vols.append({"id": i, "shape": list(m.shape), "seconds": round(time.monotonic() - t, 3), "mirror": False,
                 "empty_fallback": False})
with zipfile.ZipFile(out / "submission.zip", "w") as z:
    for i in ids:
        z.write(masks / f"{i}.tif", f"{i}.tif")
(out / "inference.json").write_text(json.dumps({"cases": len(ids), "mirror_cases": 0, "empty_fallbacks": 0,
    "seconds": round(sum(v["seconds"] for v in vols), 3), "volumes": vols}, indent=1))
for p in masks.iterdir():
    p.unlink()
masks.rmdir()
print(f"shard 0: {len(ids)} cases"); print(f"submission.zip: {len(ids)} masks")
'''

NVIDIA_STUB = r'''#!/usr/bin/env bash
case "$*" in
  *--query-gpu=name*) echo "Stub GPU, 5000 MiB, 81920 MiB, 0 %";;
  *--query-gpu=memory.used*) echo 5000;;
  *--query-compute-apps*) p=$(cat "$EXT106_TEST_SB/replay.pid" 2>/dev/null); [ -n "$p" ] && [ -e /proc/$p ] && echo "$p, 1234"; echo "1, 999";;
  *) echo stub;;
esac
'''

GEN_SANDBOX = r"""
import hashlib, json, sys, zipfile, numpy as np, tifffile
from pathlib import Path
sb = Path(sys.argv[1]); vm = sb / "vm"
def vol(k, shape=(24, 24, 24)):
    lab = np.zeros(shape, np.uint8); z = 4 + k % (shape[0] - 8); lab[z] = 1; lab[z, shape[1] // 2, shape[2] // 2] = 0
    lab[:3, :3, :3] = 2
    img = (30 + 150 * (lab == 1)).astype(np.uint8)
    return img, lab
d = vm / "data" / "organizer106_reportonly"
(d / "images").mkdir(parents=True); (d / "labels").mkdir()
sums = []
for k in range(106):
    i = f"sample_9{k:04d}"
    img, lab = vol(k, (24, 24, 24) if k % 9 else (20, 20, 20))
    tifffile.imwrite(d / "images" / f"{i}.tif", img, compression="zlib")
    if k == 5:
        tifffile.imwrite(d / "labels" / f"{i}.tif", lab, compression="lerc")       # scorer's reader cannot decode it
    elif k == 7:
        tifffile.imwrite(d / "labels" / f"{i}.tif", lab.astype(np.uint16), compression="zlib")
    else:
        tifffile.imwrite(d / "labels" / f"{i}.tif", lab, compression="zlib")
for sub in ("images", "labels"):
    for p in sorted((d / sub).glob("*.tif")):
        sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {sub}/{p.name}")
(d / "sha256sums.txt").write_text("\n".join(sums) + "\n")
(d / "README.txt").write_text("synthetic stand-in for the organizer volumes (tests only)\n")
v = vm / "data" / "val"; v.mkdir(parents=True)
rows = ["id,scroll_id,split,image,label"]
for k, (i, shape) in enumerate((("2770853879", (24, 24, 24)), ("2544642863", (20, 20, 20)))):
    img, lab = vol(k + 3, shape)
    tifffile.imwrite(v / f"{i}.tif", img, compression="zlib"); tifffile.imwrite(v / f"{i}_lab.tif", lab, compression="zlib")
    rows.append(f"{i},s{k},val,{v / (i + '.tif')},{v / (i + '_lab.tif')}")
(vm / "data" / "val_all").mkdir(); (vm / "data" / "val_all" / "manifest.csv").write_text("\n".join(rows) + "\n")
def stage(root, label):
    st = root / f"stage-{label}"; (st / "dataset").mkdir(parents=True); (st / "kernel").mkdir()
    with zipfile.ZipFile(st / "dataset" / "vesuvius-sheet-assets.zip", "w") as z:
        z.writestr("vesuvius-sheet-assets.json", json.dumps({"label": label})); z.writestr("weights/x.bin", label * 100)
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": [f"# Synthetic test package {label}\n"]},
                    {"cell_type": "code", "metadata": {}, "source": ["print(1)\n"], "outputs": [], "execution_count": None}]}
    (st / "kernel" / "papyrus-surface-detection.ipynb").write_text(json.dumps(nb))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    h = {"label": label, "archive_sha256": sha(st / "dataset" / "vesuvius-sheet-assets.zip"), "member_inventory_sha256": "0" * 64,
         "archive_bytes": (st / "dataset" / "vesuvius-sheet-assets.zip").stat().st_size,
         "notebook_sha256": sha(st / "kernel" / "papyrus-surface-detection.ipynb"),
         "recipe": {"schema": 1, "models": [{"trained_with": "nnUNetTrainer", "configuration": "3d_fullres", "epoch": 1,
                    "weight": 1.0, "source_sha256": "0" * 64}], "mirror": False, "step": 0.5, "postprocess": {}, "label": label}}
    (st / "handoff.json").write_text(json.dumps(h, indent=1))
for label in ("syn1", "syn2", "syn4", "syn5", "dry-x"):
    stage(vm / "kaggle-test", label); stage(sb / "stages", label)
stage(sb / "stages", "syn6")
"""


@pytest.fixture(scope="session")
def sb(tmp_path_factory):
    sb = tmp_path_factory.mktemp("sb")
    (sb / "bin").mkdir()
    write(sb / "fake_ssh", '#!/usr/bin/env bash\n# test stand-in for vmssh: ignore the host, run the command here\nshift\n'
                           'printf "%s\\n" "$*" >> "$(dirname "$0")/ssh_calls.log"\nexec bash -c "$*"\n')
    # the frozen packages of the sandbox (dry-x, syn6, syn7, syn8 and syn9 are not frozen)
    write(sb / "frozen_packages.txt", "# frozen packages (test)\nsyn1  frozen for the tests\n\nsyn2\nsyn4 # comment\n"
                                      "  syn5\n# syn8\nsyn9extra\n")
    write(sb / "bin" / "nvidia-smi", NVIDIA_STUB)
    for p in (sb / "fake_ssh", sb / "bin" / "nvidia-smi"):
        p.chmod(0o755)
    vm = sb / "vm"
    (vm / "metric").mkdir(parents=True)
    for n in ("venv", "vendor"):
        os.symlink(FPROJ / "work" / "metric" / n, vm / "metric" / n, target_is_directory=True)
    os.symlink(TVENV, vm / "venv", target_is_directory=True)
    write(vm / "env.sh", f"export PATH={TVENV}/bin:$PATH PYTHONDONTWRITEBYTECODE=1\n")
    write(vm / "kaggle-test" / "stage_private_sheet.py", REPLAY_STUB)
    for n in ("runs", "tmp", "stages", "notmounted"):
        (sb / n).mkdir()
    subprocess.run([str(MPY), "-c", GEN_SANDBOX, str(sb)], check=True)
    subprocess.run([str(TVENV / "bin" / "python"), "-B", str(FR / "tools" / "make_closed_labels.py"), "--manifest",
                    str(vm / "data" / "val_all" / "manifest.csv"), "--out", str(vm / "data" / "val_closed")],
                   check=True, capture_output=True)
    os.symlink(vm / "data", sb / "data", target_is_directory=True)
    lr = sb / "laptop-root"
    (lr / "scrollsurf").mkdir(parents=True)
    for n in ("__init__.py", "data.py", "evaluate.py"):
        shutil.copy(FPROJ / "scrollsurf" / n, lr / "scrollsurf" / n)
    (lr / "tools").mkdir()
    shutil.copy(FPROJ / "tools" / "setup_metric_v15.sha256", lr / "tools")
    (lr / "work" / "metric").mkdir(parents=True)
    for n in ("venv", "vendor"):
        os.symlink(FPROJ / "work" / "metric" / n, lr / "work" / "metric" / n, target_is_directory=True)
    write(sb / "score.lock")
    return sb


def drive_env(sb, extra=None):
    env = dict(os.environ, EXT106_SANDBOX=str(sb), EXT106_TEST_SB=str(sb), PATH=f"{sb}/bin:{os.environ['PATH']}",
               EXT106_TEST_REPLAY_SLEEP="0.03", EXT106_FREEZE_EPOCH="0")      # the sandbox runs after the freeze
    env.pop("EXT106_FROZEN", None)
    env.update(extra or {})
    return env


def drive(sb, *args, extra=None, timeout=900, driver=None):
    return subprocess.run(["bash", str(driver or DRIVER), *map(str, args)], capture_output=True, text=True,
                          env=drive_env(sb, extra), timeout=timeout)


def ssh_calls(sb):
    p = sb / "ssh_calls.log"
    return len(p.read_text().splitlines()) if p.exists() else 0


def vm_runs(sb):
    return sorted(p.name for p in (sb / "vm" / "ext106").iterdir()) if (sb / "vm" / "ext106").is_dir() else []


def test_check_paths_and_refusals(sb):
    r = drive(sb, "syn1", "--check")
    assert r.returncode == 0 and "CHECK OK (nothing claimed or started)" in r.stdout, r.stdout + r.stderr
    r = drive(sb, "dry-x", "--check")                                     # D3: the refusal applies to --check too
    assert r.returncode == 1 and "CHECK FAIL: a dry/test package" in r.stdout
    r = drive(sb, "dry-x")
    assert r.returncode == 1 and "REFUSED: a dry/test package" in r.stderr
    assert drive(sb, "dry-x", "--check", "--test").returncode == 0
    r = drive(sb, "nosuch", "--check")
    assert r.returncode == 1 and "CHECK FAIL: no complete staged package" in r.stdout
    (sb / "vm" / "kaggle-test" / "stage-syn5" / "kernel" / "papyrus-surface-detection.ipynb").rename(sb / "nb.tmp")
    r = drive(sb, "syn5", "--check")                                     # the runner needs the notebook too
    (sb / "nb.tmp").rename(sb / "vm" / "kaggle-test" / "stage-syn5" / "kernel" / "papyrus-surface-detection.ipynb")
    assert r.returncode == 1 and "CHECK FAIL: no complete staged package" in r.stdout
    r = drive(sb, "syn1", "--check", "--attempt", "2")
    assert r.returncode == 1 and "needs the earlier attempt" in r.stdout
    for bad in (["syn1", "--poll", "2"], ["syn1", "--workers", "9"], ["syn1", "--bogus"], ["syn1", "--workers"],
                ["syn1", "syn2"], ["syn1", "--test", "--attempt", "2"]):
        assert drive(sb, *bad).returncode == 1, bad
    # D8: F: not mounted -> nothing claimed, started or written
    nf = {"EXT106_FMOUNT": str(sb / "notmounted")}
    r = drive(sb, "syn1", "--check", extra=nf)
    assert r.returncode == 1 and "CHECK FAIL: F: is not available" in r.stdout
    r = drive(sb, "syn1", extra=nf)
    assert r.returncode == 1 and "F: is not available" in r.stderr
    assert vm_runs(sb) == [] and list((sb / "runs").iterdir()) == []


def test_freeze_gate_refuses_real_runs(sb):
    """A real run before the freeze, or of a package that is not frozen, is refused on the laptop before any VM
    contact; --check reports the gate (exit 0); EXT106_FROZEN=1 counts as frozen on purpose but does not lift the freeze."""
    early = {"EXT106_FREEZE_EPOCH": "4102444800"}                          # a freeze in 2100
    n = ssh_calls(sb)
    r = drive(sb, "syn5", extra=early)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "REFUSED: a real run reads the sealed organizer volumes: before the freeze" in r.stderr
    assert "Nothing claimed or started" in r.stderr and ssh_calls(sb) == n            # no VM contact at all
    r = drive(sb, "syn5", "--attempt", "2", extra=early)                             # a retry is a real run too
    assert r.returncode == 1 and "before the freeze" in r.stderr and ssh_calls(sb) == n
    r = drive(sb, "syn5", "--check", extra=early)
    assert r.returncode == 0 and "NOT YET" in r.stdout and "gate: frozen package: listed in" in r.stdout, r.stdout + r.stderr
    assert "CHECK OK (nothing claimed or started) BUT A REAL RUN IS REFUSED NOW (before the freeze" in r.stdout
    # after the freeze: only a frozen package (first word of a line of frozen_packages.txt; '#' starts a comment)
    for label in ("syn8", "syn9"):                       # '# syn8' is a comment; 'syn9extra' is another label
        shutil.copytree(sb / "vm" / "kaggle-test" / "stage-syn5", sb / "vm" / "kaggle-test" / f"stage-{label}")
        n = ssh_calls(sb)
        r = drive(sb, label)
        assert r.returncode == 1 and f"{label} is not a frozen package" in r.stderr and ssh_calls(sb) == n, r.stderr
        r = drive(sb, label, "--check")
        assert r.returncode == 0 and "frozen package: NOT MET" in r.stdout and "BUT A REAL RUN IS REFUSED NOW" in r.stdout
    r = drive(sb, "syn8", "--check", extra={"EXT106_FROZEN": "1"})
    assert r.returncode == 0 and "frozen package: EXT106_FROZEN=1" in r.stdout and "REFUSED NOW" not in r.stdout
    r = drive(sb, "syn8", "--check", extra=dict(early, EXT106_FROZEN="1"))
    assert r.returncode == 0 and "REFUSED NOW (before the freeze" in r.stdout and "not a frozen package" not in r.stdout
    r = drive(sb, "syn5", "--check", extra={"EXT106_FREEZE_EPOCH": "soon"})
    assert r.returncode == 1 and "EXT106_FREEZE_EPOCH must be a number" in r.stderr
    assert vm_runs(sb) == [] and list((sb / "runs").iterdir()) == []


def test_real_run_end_to_end(sb):
    r = drive(sb, "syn1", "--workers", "3", "--poll", "5", extra={"EXT106_TEST_REPLAY_SLEEP": "0.1"})
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    run, dest = sb / "vm" / "ext106" / "syn1", sb / "runs" / "ext106" / "syn1"
    assert (run / "STATUS").read_text().strip() == "complete"
    assert "masks written:" in out and "RESULTS.sha256 verified on the laptop copy" in out
    # D1: both lists verify on the VM side, RESULTS.sha256 on the pulled copy
    for folder, lists in ((run, ("RESULTS.sha256", "RESULTS_vm_only.sha256")), (dest, ("RESULTS.sha256",))):
        for lst in lists:
            v = subprocess.run(["sha256sum", "--quiet", "-c", lst], cwd=folder, capture_output=True, text=True)
            assert v.returncode == 0, (folder, lst, v.stdout, v.stderr)
    assert "OK" in (dest / "laptop_verify.txt").read_text() and not (dest / "masks").exists()
    assert len(listed(run / "RESULTS_vm_only.sha256")) == 2 * 106 + 2       # masks + hole-filled labels + 2 uint8 copies
    # D5: the run's own kit; no shared tools folder, no temporary kit left behind
    meta = json.loads((run / "meta.json").read_text())
    assert meta["kit_dir"] == str(run / "kit") and "ext106_helper.py" in meta["kit_sha256"]
    assert not (sb / "vm" / "tools_ext106").exists() and not list((sb / "tmp").glob("ext106-kit.*"))
    # D2/D4: the PID file of the runner
    pid, boot, start, sid = (run / "PID").read_text().split()
    assert boot == BOOT and pid == sid
    # D9: the uint8 copies (one LERC label the scorer's reader cannot decode, one uint16 label) and the scorer plan
    rec = json.loads((dest / "record.json").read_text())
    assert rec["preflight"]["converted"] == ["sample_90005", "sample_90007"]
    assert rec["scorers"]["raw"]["use"] == 3 and rec["number_of_volumes"] == {"raw": 106, "closed": 106}
    assert "ETA: " in (run / "preflight.log").read_text() and rec["preflight"]["eta"]["workers"] == 3
    assert "ETA: " in (run / "run.log").read_text() and "memory: 3 scorer" in (run / "run.log").read_text()
    assert any("converted to uint8" in w for w in rec["warnings"])
    # D10a: GPU samples tag the replay process (this run's session) as ours, an unrelated process as other
    samples = (run / "gpu_samples.txt").read_text()
    assert ":1234:ours" in samples and " 1:999:other" in samples
    assert rec["gpu"]["peak_replay_mib"] == 1234
    # freeze gate: the run's kit carries the driver's record (pulled with the results); the record does not claim
    # completion (STATUS does); the pull used the run's own exclusions
    gate = (run / "kit" / "frozen_gate.txt").read_text()
    assert gate.startswith("label: syn1\n") and "frozen: listed in" in gate and "syn1 frozen for the tests" in gate
    assert (dest / "kit" / "frozen_gate.txt").read_text() == gate and "kit/frozen_gate.txt" in listed(dest / "RESULTS.sha256")
    assert "gate: freeze" in out and "passed" in out and rec["status"].startswith("finalized")
    assert "pull exclusions from the run's own kit" in out
    # one report per label: a second run and a retry of a complete run are refused
    r2 = drive(sb, "syn1", "--poll", "5")
    assert r2.returncode == 1 and "REFUSED" in r2.stderr and "one report per label" in r2.stderr
    r3 = drive(sb, "syn1", "--attempt", "2", "--check")
    assert r3.returncode == 1 and "CHECK FAIL" in r3.stdout


def test_test_mode_with_laptop_comparison(sb):
    # --test reads only the 2 non-sealed validation CTs: allowed before the freeze (here: a freeze in 2100)
    r = drive(sb, "syn1", "--test", "--workers", "2", "--poll", "5",
              extra={"EXT106_TEST_REPLAY_SLEEP": "2.5", "EXT106_FREEZE_EPOCH": "4102444800"})
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    dest = sorted((sb / "runs" / "ext106-dry").glob("syn1-*"))[-1]
    assert not (dest / "kit" / "frozen_gate.txt").exists() and "gate:" not in out
    for lab in ("raw", "closed"):
        assert "MATCH" in (dest / "laptop-check" / f"compare_{lab}.txt").read_text()
    rec = json.loads((dest / "record.json").read_text())
    assert rec["closed_check"] == {"2770853879": "identical", "2544642863": "identical"}
    assert rec["estimate_106"]["volumes"] == 106 and "total_min" in rec["estimate_106"]
    assert subprocess.run(["sha256sum", "--quiet", "-c", "RESULTS.sha256"], cwd=dest).returncode == 0
    assert ":1234:ours" in (sb / "vm" / "ext106-dry" / dest.name / "gpu_samples.txt").read_text()


def fake_attempt(sb, name, status, pid_line=None, age=None):
    run = sb / "vm" / "ext106" / name
    assert run.parent.parent.parent == sb
    if run.exists():
        shutil.rmtree(run)
    write(run / "run.log", "== 10:00:00Z x\n")
    if status is not None:
        write(run / "STATUS", status + "\n")
    if pid_line is not None:
        write(run / "PID", pid_line + "\n")
    if age:
        backdate(run, age)
    return run


def test_retry_rules(sb):
    dead = f"{finished_pid()} {BOOT} 1 999999999"
    fake_attempt(sb, "syn2", "running replay", dead, age=3600)
    r = drive(sb, "syn2", "--attempt", "2", "--check")
    assert r.returncode == 0 and "would mark" in r.stdout and "is marked failed before the retry" in r.stdout, r.stdout + r.stderr
    fake_attempt(sb, "syn2", "running replay", dead)                       # dead, but changed just now
    r = drive(sb, "syn2", "--attempt", "2", "--check")
    assert r.returncode == 1 and "with no live process, but a file changed" in r.stdout
    p = subprocess.Popen(["sleep", "4"], start_new_session=True)
    start, sid = stat_fields(p.pid)
    fake_attempt(sb, "syn2", "running replay", f"{p.pid} {BOOT} {start} {sid}", age=3600)
    r = drive(sb, "syn2", "--attempt", "2", "--check")                      # alive: refused, re-attach instead
    assert r.returncode == 1 and "is still running" in r.stdout and "--pull" in r.stdout
    fake_attempt(sb, "syn2", "failed replay: replay exit 1 (replay.log)", f"{p.pid} {BOOT} {start} {sid}")
    r = drive(sb, "syn2", "--attempt", "2", "--check")                      # failed, but a process of it still runs
    assert r.returncode == 1 and "is still running" in r.stdout
    p.wait()
    r = drive(sb, "syn2", "--attempt", "2", "--check")
    assert r.returncode == 0 and "retry of" in r.stdout
    fake_attempt(sb, "syn2", "complete", dead, age=3600)
    r = drive(sb, "syn2", "--attempt", "2", "--check")
    assert r.returncode == 1 and "is complete" in r.stdout
    r = drive(sb, "syn2", "--attempt", "3", "--check")
    assert r.returncode == 1 and "needs the earlier attempt" in r.stdout and "syn2.attempt2" in r.stdout
    # a real retry after a dead attempt: the dead one is marked failed, the retry runs to completion
    fake_attempt(sb, "syn2", "running score-raw", dead, age=3600)
    r = drive(sb, "syn2", "--attempt", "2", "--poll", "5")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (sb / "vm" / "ext106" / "syn2" / "STATUS").read_text().startswith("failed score-raw: VM process gone")
    assert (sb / "vm" / "ext106" / "syn2.attempt2" / "STATUS").read_text().strip() == "complete"
    assert (sb / "runs" / "ext106" / "syn2.attempt2" / "SUMMARY.txt").is_file()


def test_failed_run_then_retry(sb):
    marker = write(sb / "vm" / "kaggle-test" / "stage-syn4" / "FAIL_REPLAY")
    r = drive(sb, "syn4", "--poll", "5")
    assert r.returncode == 1 and "VM run failed replay: replay exit" in r.stderr, r.stdout + r.stderr
    assert (sb / "runs" / "ext106" / "syn4" / "run.log").is_file() and "no RESULTS.sha256" in r.stdout
    marker.unlink()
    r = drive(sb, "syn4", "--attempt", "2", "--poll", "5")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (sb / "vm" / "ext106" / "syn4" / "STATUS").read_text().startswith("failed replay")


def test_dead_job_is_detected_while_waiting(sb):
    name = "syn1-20261204-000000"
    run = sb / "vm" / "ext106-dry" / name
    write(run / "meta.json", json.dumps({"label": "syn1"}))
    write(run / "STATUS", "running score-raw\n")
    write(run / "run.log", "== 10:00:00Z running score-raw\n")
    write(run / "PID", f"{finished_pid()} {BOOT} 1 999999999\n")
    backdate(run, 7200)
    r = drive(sb, "--pull", run, "--poll", "5", extra={"EXT106_DEAD_AFTER": "60"})
    assert r.returncode == 1 and "VM run failed score-raw: VM process gone" in r.stderr, r.stdout + r.stderr
    assert "pull exclusions from this kit's helper (no kit copy in" in r.stdout          # a run without its own kit
    assert (run / "STATUS").read_text().startswith("failed score-raw: VM process gone")
    assert (sb / "runs" / "ext106-dry" / name / "STATUS").is_file()


def test_concurrent_runs_keep_their_own_kits(sb):
    env = drive_env(sb)
    procs = [subprocess.Popen(["bash", str(DRIVER), *a], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
             for a in (["syn5", "--workers", "2", "--poll", "5"], ["syn2", "--test", "--workers", "2", "--poll", "5"])]
    assert env.get("EXT106_FREEZE_EPOCH") == "0"
    outs = [p.communicate(timeout=900)[0] for p in procs]
    assert [p.returncode for p in procs] == [0, 0], outs
    kits = {json.loads((sb / "vm" / "ext106" / "syn5" / "meta.json").read_text())["kit_dir"]}
    kits |= {json.loads(m.read_text())["kit_dir"] for m in (sb / "vm" / "ext106-dry").glob("syn2-*/meta.json")}
    assert len(kits) == 2 and not list((sb / "tmp").glob("ext106-kit.*"))


def test_copy_stage(sb):
    r = drive(sb, "syn6", "--copy-stage")
    assert r.returncode == 0 and "copied to the VM" in r.stdout, r.stdout + r.stderr
    dst = sb / "vm" / "kaggle-test" / "stage-syn6"
    assert (dst / "handoff.json").read_bytes() == (sb / "stages" / "stage-syn6" / "handoff.json").read_bytes()
    assert not Path(str(dst) + ".part").exists()
    r = drive(sb, "syn6", "--copy-stage")
    assert r.returncode == 0 and "already present, identical" in r.stdout
    assert drive(sb, "syn6", "--check").returncode == 0                   # now staged on the (sandbox) VM
    h = json.loads((sb / "stages" / "stage-syn5" / "handoff.json").read_text())
    shutil.copytree(sb / "stages" / "stage-syn5", sb / "stages" / "stage-syn7")
    shutil.copytree(sb / "stages" / "stage-syn6", sb / "vm" / "kaggle-test" / "stage-syn7")   # another package, same label
    r = drive(sb, "syn7", "--copy-stage")
    assert r.returncode == 1 and "with another" in r.stderr and h["label"] == "syn5"
    r = drive(sb, "nolaptopstage", "--copy-stage")
    assert r.returncode == 1 and "no complete laptop stage" in r.stderr


def test_m7_stage_checks():
    m7 = Path.home() / "vesuvius-work" / "kaggle"
    old, new = m7 / "stage-m7only-1204", m7 / "stage-m7only-1204b"
    if not new.is_dir():
        pytest.skip("no stage-m7only-1204b on this machine")
    r = subprocess.run(["python3", "-B", str(KIT / "build_m7only.py"), "--check-stage", str(new)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    if old.is_dir():
        r = subprocess.run(["python3", "-B", str(KIT / "build_m7only.py"), "--check-stage", str(old)], capture_output=True, text=True)
        assert r.returncode == 1 and "self-trained" in r.stdout
    nb = json.loads((new / "kernel" / "papyrus-surface-detection.ipynb").read_text())
    intro = "".join(nb["cells"][0]["source"])
    assert "1st-place team" in intro and "surface_m7_nnunet" in intro
    for word in ("self-trained", "fused", "Our models"):
        assert word not in intro


# ------------------------------------------------------------------------------------- 4 Dec 22:45: freeze gate etc.
def test_freeze_epoch_override_is_for_the_sandbox_only(tmp_path):
    """EXT106_FREEZE_EPOCH moves the freeze only inside the test sandbox (driver) or a sandbox VM root (runner)."""
    lines = DRIVER.read_text().splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("FREEZE=1796472000"))
    j = next(k for k in range(i, len(lines)) if lines[k] == "fi")
    for extra, want in (({}, "1796472000"), ({"EXT106_SANDBOX": str(tmp_path)}, "0")):
        env = dict(os.environ, EXT106_FREEZE_EPOCH="0", W=str(tmp_path))
        env.pop("EXT106_SANDBOX", None)
        env.update(extra)
        r = subprocess.run(["bash", "-c", "\n".join(lines[i:j + 1]) + '\necho "FREEZE=$FREEZE"'], env=env,
                           capture_output=True, text=True)
        assert r.stdout.strip().splitlines()[-1] == f"FREEZE={want}", r.stdout + r.stderr
    vm = (KIT / "ext106_vm.sh").read_text().splitlines()
    k = next(n for n, ln in enumerate(vm) if ln.startswith("FREEZE=1796472000"))
    for extra, want in (({}, "1796472000"), ({"EXT106_VMROOT": str(tmp_path)}, "0")):
        env = dict(os.environ, EXT106_FREEZE_EPOCH="0")
        env.pop("EXT106_VMROOT", None)
        env.update(extra)
        r = subprocess.run(["bash", "-c", "\n".join(vm[k:k + 2]) + '\necho "FREEZE=$FREEZE"'], env=env,
                           capture_output=True, text=True)
        assert r.stdout.strip() == f"FREEZE={want}", r.stdout + r.stderr
    date = lambda *a, **e: subprocess.run(["date", *a], capture_output=True, text=True,  # noqa: E731
                                          env=dict(os.environ, **e)).stdout.strip()
    assert date("-d", "2026-12-05 12:00 UTC", "+%s") == "1796472000"
    assert date("-d", "@1796472000", "+%F %H:%M %Z", TZ="Europe/Berlin") == "2026-12-05 13:00 CET"


def test_vm_runner_freeze_gate(sb):
    """The VM runner refuses the organizer folder on its own: before the freeze, or without the driver's record for
    this label; it fails in its data stage before the first access."""
    for case, epoch, record, want in (
            ("early", "4102444800", "label: syn1\n", "failed data: before the freeze"),
            ("norecord", "0", None, "failed data: no frozen-package record for syn1"),
            ("otherlabel", "0", "label: syn2\n", "failed data: no frozen-package record for syn1")):
        run = sb / "vm" / "gate-test" / case
        (run / "kit").mkdir(parents=True)
        for n in ("ext106_vm.sh", "ext106_helper.py"):
            shutil.copy(KIT / n, run / "kit" / n)
        if record:
            write(run / "kit" / "frozen_gate.txt", record)
        env = drive_env(sb, {"EXT106_VMROOT": str(sb / "vm"), "EXT106_FREEZE_EPOCH": epoch})
        r = subprocess.run(["bash", str(run / "kit" / "ext106_vm.sh"), "real", "syn1", str(run), "1"],
                           capture_output=True, text=True, env=env, timeout=300)
        assert r.returncode == 1 and "running data" in r.stdout, r.stdout + r.stderr
        assert (run / "STATUS").read_text().startswith(want), (case, (run / "STATUS").read_text())
        assert (run / "plan.csv").read_text() == "id,scroll_id,image,label\n"
        assert not (run / "data_verify.txt").exists() and not (run / "data.json").exists()


def test_runner_stops_before_the_replay_when_one_scorer_cannot_fit(tmp_path):
    text = (KIT / "ext106_vm.sh").read_text()
    lines = text.splitlines()
    i = next(k for k, ln in enumerate(lines) if '.get("memory",{}).get("fits",True)' in ln)
    block = "\n".join(lines[i:i + 2])
    assert lines[i + 1].lstrip().startswith("|| fail")
    assert text.index("hpy preflight") < text.index(block) < text.index("begin inputs") < text.index("begin replay")
    for pf, rc in (({"memory": {"fits": False}}, 1), ({"memory": {"fits": True}}, 0), ({"volumes": []}, 0)):
        write(tmp_path / "preflight.json", json.dumps(pf))
        script = f'MPY={MPY}\nfail() {{ echo "FAILED: $*"; exit 1; }}\n{block}\necho passed\n'
        r = subprocess.run(["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True)
        assert r.returncode == rc, (pf, r.stdout, r.stderr)
        assert ("FAILED: one scorer would need more than 90% of MemAvailable" in r.stdout) == (rc == 1)


def test_pull_uses_the_run_kit_exclusions(sb, tmp_path):
    """A kit edited after a run started (here: its helper excludes code/ from the pull) still pulls that run with the
    exclusions of the run's own kit copy, so the laptop checksum check passes."""
    src = sb / "vm" / "ext106" / "syn1"
    if not (src / "RESULTS.sha256").is_file():
        pytest.skip("needs the completed syn1 run of test_real_run_end_to_end")
    run = sb / "vm" / "ext106" / "syn1-pullcopy"
    shutil.copytree(src, run, symlinks=True)
    kit2 = tmp_path / "kit2"
    kit2.mkdir()
    for n in ("ext106.sh", "ext106_vm.sh", "ext106_helper.py", "build_m7only.py"):
        shutil.copy2(KIT / n, kit2 / n)
    h = kit2 / "ext106_helper.py"
    t = h.read_text()
    assert t.count('PULL_EXCLUDES = ["/in/",') == 1
    h.write_text(t.replace('PULL_EXCLUDES = ["/in/",', 'PULL_EXCLUDES = ["/code/", "/in/",'))
    r = drive(sb, "--pull", run, "--poll", "5", driver=kit2 / "ext106.sh")
    out = r.stdout + r.stderr
    assert r.returncode == 0 and "RESULTS.sha256 verified on the laptop copy" in out, out
    assert f"pull exclusions from the run's own kit ({run}/kit/ext106_helper.py)" in out
    assert (sb / "runs" / "ext106" / "syn1-pullcopy" / "code" / "stage_private_sheet.py").is_file()


def test_f_drive_lost_before_the_copy(sb):
    """F: is checked again before the pulled results are copied there (hours after the start)."""
    dry = sb / "vm" / "ext106-dry"
    before = set(dry.glob("syn5-*")) if dry.is_dir() else set()
    p = subprocess.Popen(["bash", str(DRIVER), "syn5", "--test", "--workers", "1", "--poll", "5"], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, env=drive_env(sb, {"EXT106_TEST_REPLAY_SLEEP": "3"}))
    new = None
    for _ in range(1200):
        found = [q for q in dry.glob("syn5-*") if q not in before] if dry.is_dir() else []
        if found:
            new = found[0]
            break
        time.sleep(0.05)
    assert new is not None, p.communicate(timeout=900)[0]
    (sb / "runs").rename(sb / "runs.away")                   # the run was claimed after the start-time check
    try:
        out = p.communicate(timeout=900)[0]
    finally:
        (sb / "runs.away").rename(sb / "runs")
    assert p.returncode == 1 and "F: is not available now" in out and "nothing written to F:" in out, out
    stg = sb / "tmp" / "ext106-pull" / new.name
    assert f"the pulled copy is kept in {stg}" in out and (stg / "RESULTS.sha256").is_file()
    assert not (sb / "runs" / "ext106-dry" / new.name).exists()
    v = subprocess.run(["sha256sum", "--quiet", "-c", "RESULTS.sha256"], cwd=stg, capture_output=True, text=True)
    assert v.returncode == 0, v.stdout + v.stderr             # the kept copy is complete and verifies


M7_SHA = "17465b77591b794638e671f1a9f79c4cf1e79821f302e6fc235e3725e5da7d7e"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_of(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def m7_stage(root, label, described=True):
    """A synthetic M7-only laptop stage: the stock notebook of the project's stage tool, with build_m7only's
    introduction (described=True) or the stock introduction of a fused package of our own weights (False)."""
    bm = load_module("build_m7only_t", KIT / "build_m7only.py")
    tool = bm.load_stage_tool(FPROJ)
    st = root / f"stage-{label}"
    (st / "dataset").mkdir(parents=True)
    (st / "kernel").mkdir()
    zpath = st / "dataset" / "vesuvius-sheet-assets.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("vesuvius-sheet-assets.json", json.dumps({"label": label}))
        z.writestr("weights/m7.bin", label * 50)
    credit = ("surface_m7_nnunet (public checkpoint, Apache-2.0) is the nnU-Net component of the 1st-place solution "
              "(test): it was trained by the 1st-place team, and all credit for it goes to them.")
    marker, asha = "1" * 64, sha256_of(zpath)
    nb = tool.notebook(marker, asha, credit)
    if described:
        nb["cells"][0]["source"] = list(bm.intro(credit, 0.5, False, "m7_med15_lut_d2k"))
    nbp = st / "kernel" / "papyrus-surface-detection.ipynb"
    nbp.write_text(json.dumps(nb, indent=1) + "\n")
    h = {"label": label, "archive_sha256": asha, "member_inventory_sha256": marker, "archive_bytes": zpath.stat().st_size,
         "notebook_sha256": sha256_of(nbp), "credit": credit,
         "recipe": {"schema": 1, "models": [{"trained_with": "nnUNetTrainer_4000epochs", "configuration": "3d_fullres",
                                             "epoch": 4000, "weight": 1.0, "source_sha256": M7_SHA}],
                    "mirror": False, "step": 0.5, "postprocess": {}, "label": label}}
    (st / "handoff.json").write_text(json.dumps(h, indent=1))
    return st


def test_copy_stage_checks_m7_only_packages(sb):
    m7_stage(sb / "stages", "m7only-t1")
    r = drive(sb, "m7only-t1", "--copy-stage")
    assert r.returncode == 0 and "OK (M7-only introduction" in r.stdout and "copied to the VM" in r.stdout, r.stdout + r.stderr
    m7_stage(sb / "stages", "m7only-t2", described=False)          # like the superseded stage-m7only-1204
    r = drive(sb, "m7only-t2", "--copy-stage")
    assert r.returncode == 1 and "REFUSED" in r.stderr and "not a correctly described M7-only package" in r.stderr
    assert "self-trained" in r.stdout and not (sb / "vm" / "kaggle-test" / "stage-m7only-t2").exists()
    m7_stage(sb / "stages", "pubonly-t3", described=False)         # any label: every model is the public checkpoint
    r = drive(sb, "pubonly-t3", "--copy-stage")
    assert r.returncode == 1 and "not a correctly described M7-only package" in r.stderr
    assert not (sb / "vm" / "kaggle-test" / "stage-pubonly-t3").exists()


def test_no_bytecode_from_the_kit_scripts():
    """Every shell script of the kit exports PYTHONDONTWRITEBYTECODE=1 before its first python call, and every python
    call also passes -B; build_m7only.py loads the project's stage tool without caching it."""
    py = r'(?:python3?|"\$(?:MPY|TPY|LPY)"|"\$run/\$wd/venv/bin/python")'
    call = re.compile(r'(?:^|[\s;&|(`])' + py + r'(?=\s)(?!\s+-B\b)')
    anycall = re.compile(r'(?:^|[\s;&|(`])' + py + r'(?=\s)')
    for name in ("ext106.sh", "ext106_vm.sh", "stage_m7only.sh"):
        lines = (KIT / name).read_text().splitlines()
        code = [(k, re.split(r"\s#", ln, maxsplit=1)[0]) for k, ln in enumerate(lines)      # without comments
                if not ln.lstrip().startswith("#")]
        exp = next(k for k, ln in code if ln.startswith("export PYTHONDONTWRITEBYTECODE=1"))
        first = next(k for k, ln in code if anycall.search(ln))
        assert exp < first, (name, exp + 1, first + 1)
        bad = [(k + 1, ln.strip()) for k, ln in code if call.search(ln)]
        assert not bad, (name, bad)
    assert "sys.dont_write_bytecode = True" in (KIT / "build_m7only.py").read_text()


def test_stage_m7only_credit_line():
    """Line 17 holds the default credit sentence (the plan points there); it fits the M7-only and the own + M7 package."""
    lines = (KIT / "stage_m7only.sh").read_text().splitlines()
    assert lines[16].startswith('CREDIT=${CREDIT:-"surface_m7_nnunet (public checkpoint, Apache-2.0) is the nnU-Net')
    credit = lines[16].split(':-"', 1)[1].rsplit('"}', 1)[0]
    bm = load_module("build_m7only_c", KIT / "build_m7only.py")
    assert "1st-place team" in credit and "all credit for it goes to them" in credit and not bm.FORBIDDEN.search(credit)
    assert "The model is" not in credit and "report-only" not in credit
    r = subprocess.run(["bash", str(KIT / "stage_m7only.sh"), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "M7-only package" in r.stdout and "CREDIT=" not in r.stdout, r.stdout + r.stderr
