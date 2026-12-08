"""Helper of the ext106 kit (report-only scoring of a staged package on the 106 organizer volumes).

Most subcommands are stdlib only. `preflight` and `closed-check` need numpy, tifffile and scrollsurf.data.read_volume
(the official scorer's own TIFF reader): run them with the metric venv and PYTHONPATH=<kit>/metric_root. `state` and
`pull-excludes` run with any python3 >= 3.8 (the laptop driver pipes this file to the VM's python3 for `state`).

    stage-info   --stage DIR [--laptop-handoff FILE]         package identity -> JSON on stdout (exit 1 on a mismatch)
    preflight    --plan CSV --out RUN [--stage-json F] [--workers N] [--test-record F]
                                                             every label readable by the scorer (else a uint8 copy that
                                                             it reads back identically), shapes = image shapes; memory
                                                             check and ETA from the real shapes
    workers      --preflight JSON --requested N --out JSON   scorer processes that fit in memory (prints the number)
    split        --manifest CSV --workers N --dir D --metric M  per-worker METRIC_DIR folders (venv/vendor links, cache)
    merge        --manifest CSV --dir D --labels L --out JSON  merge the workers' official outputs
    closed-check --made CSV --shipped CSV --out JSON         remade hole-filled labels == shipped ones (TEST only)
    gpu          --samples FILE --out JSON                   peak GPU memory of this run's replay processes
    finalize     --run RUN                                   scores.csv, SUMMARY.txt, record.json
    seal         --run RUN                                   RESULTS_vm_only.sha256, then RESULTS.sha256 (written last)
    state        --run RUN [--dead-after S] [--mark-dead]    status / progress / liveness, 3 lines (laptop driver)
    pull-excludes                                            the laptop pull's rsync --exclude arguments
    compare      --vm JSON --laptop JSON --tol T             per-volume equality of two official outputs

Checksums: RESULTS.sha256 lists, with paths relative to the run folder, every regular file that the laptop pull copies
except STATUS and run.log (they change after the seal), so `cd RUN && sha256sum -c RESULTS.sha256` passes on the VM and
on the laptop copy. RESULTS_vm_only.sha256 (itself listed in RESULTS.sha256) lists the files that stay on the VM: the
unpacked masks (also inside out/submission.zip), the hole-filled label TIFFs and any uint8 label copies.
Liveness: the VM runner writes RUN/PID = "pid boot_id starttime session"; a run is alive while that process (same boot,
same start time) or any other process of its session exists.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

METRICS = ("composite", "toposcore", "surface_dice", "voi_score")
FIELDS = ("id", "scroll_id", "split", "image", "label")
# Scorer memory per voxel of the largest volume: peak RSS 5152 MiB at 320^3 and 2715 MiB at 256^3 (4 Dec) = 165-170 B.
BYTES_PER_VOXEL, MEM_FRACTION, MEM_HARD = 170, 0.7, 0.9
# Default ETA rates (4 Dec dry run on this VM beside the training: one model, no mirroring, 2 scorers in parallel):
# replay 24.8 s and scoring 78.54 s per label version for one 320^3 CT; data + preflight + inputs + masks + hole filling
# 5 s for 320^3 + 256^3; setup + package 1 s; notebook start-up (archive check, imports) about 23 s.
V320 = 320 ** 3
RATES_DEFAULT = {"replay_s_per_voxel": 24.8 / V320, "score_s_per_voxel": 78.54 / V320,
                 "other_s_per_voxel": 5.0 / (V320 + 256 ** 3), "replay_overhead_s": 23.0, "fixed_s": 1.0,
                 "scorers_in_parallel": 2}
RATE_KEYS = ("replay_s_per_voxel", "score_s_per_voxel", "other_s_per_voxel", "replay_overhead_s", "fixed_s")
NOTEBOOK_MINUTES = 535          # the notebook's own time guard (mirroring off, then empty masks)
# Files of a run folder: never hashed nor pulled / hashed for the VM only / written after the seal.
SKIP_DIRS = {"in", "tmp", ".cache", "__pycache__"}
VM_ONLY_TOP = {"masks", "labels-u8"}
LIVE_FILES = {"STATUS", "run.log", "RESULTS.sha256", ".replay_done"}
PULL_EXCLUDES = ["/in/", "tmp/", ".cache/", "__pycache__/", "masks/", "/labels-u8/", "/labels-closed/*.tif",
                 "/.replay_done"]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rjson(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def wjson(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def wtext(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows, fields=FIELDS):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ------------------------------------------------------------------------------------------------------ stage-info
def cmd_stage_info(a):
    st = Path(a.stage)
    arc, nb, ho = st / "dataset" / "vesuvius-sheet-assets.zip", st / "kernel" / "papyrus-surface-detection.ipynb", st / "handoff.json"
    for p in (arc, nb, ho):
        if not p.is_file():
            sys.exit(f"stage incomplete: {p} missing")
    h = rjson(ho)
    info = {"stage": str(st), "archive_sha256": sha256(arc), "archive_bytes": arc.stat().st_size,
            "notebook_sha256": sha256(nb), "handoff_sha256": sha256(ho), "handoff": h}
    info["archive_matches_handoff"] = info["archive_sha256"] == h.get("archive_sha256")
    info["notebook_matches_handoff"] = info["notebook_sha256"] == h.get("notebook_sha256")
    try:   # what the package says about itself (first line of the notebook's introduction)
        cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
        info["notebook_title"] = "".join(cells[0]["source"]).splitlines()[0] if cells[0]["cell_type"] == "markdown" else None
    except (ValueError, KeyError, IndexError):
        info["notebook_title"] = None
    r = h.get("recipe", {})
    info["recipe_summary"] = {"label": r.get("label"), "mirror": r.get("mirror"), "step": r.get("step"),
                              "fusion": r.get("fusion", "prob"), "credit": h.get("credit"),
                              "models": [{k: m.get(k) for k in ("trained_with", "configuration", "epoch", "weight",
                                                                "source_sha256")} for m in r.get("models", [])],
                              "postprocess_sha1_16": hashlib.sha1(json.dumps(r.get("postprocess"), sort_keys=True)
                                                                  .encode()).hexdigest()[:16]}
    if a.laptop_handoff:
        lh = rjson(a.laptop_handoff)
        info["laptop_archive_sha256"] = lh.get("archive_sha256")
        info["laptop_matches"] = lh.get("archive_sha256") == info["archive_sha256"]
    print(json.dumps(info, indent=1))
    ok = info["archive_matches_handoff"] and info["notebook_matches_handoff"] and info.get("laptop_matches", True)
    sys.exit(0 if ok else 1)


# ------------------------------------------------------------------------------------------ memory, rates and ETA
def mem_available(meminfo="/proc/meminfo"):
    for ln in Path(meminfo).read_text().splitlines():
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1]) * 1024
    raise ValueError(f"no MemAvailable line in {meminfo}")


def worker_plan(max_voxels, requested, n_volumes, meminfo):
    """Scorer processes: at most `requested`, at most one per volume, and as many as fit in MEM_FRACTION of
    MemAvailable at BYTES_PER_VOXEL per voxel of the largest volume (never fewer than 1)."""
    avail = mem_available(meminfo)
    per = BYTES_PER_VOXEL * max_voxels
    cap = int(MEM_FRACTION * avail // per)
    return {"requested": requested, "largest_volume_voxels": max_voxels, "bytes_per_scorer_estimate": per,
            "mem_available_bytes": avail, "memory_cap": cap, "use": max(1, min(requested, cap, n_volumes)),
            "fits": per <= MEM_HARD * avail, "measured_utc": utc()}


def plan_text(p):
    return (f"{p['use']} scorer process(es) (requested {p['requested']}; memory cap {p['memory_cap']}: largest volume "
            f"{p['largest_volume_voxels']:,} voxels x {BYTES_PER_VOXEL} B = {p['bytes_per_scorer_estimate'] / 2**30:.1f} GiB "
            f"each, {MEM_FRACTION:.0%} of MemAvailable {p['mem_available_bytes'] / 2**30:.1f} GiB)")


def makespan(times, workers):
    """Wall time of one scoring pass: `split` gives worker k the rows k, k+n, k+2n, ... (manifest order)."""
    n = max(1, min(workers, len(times)))
    return max(sum(times[k::n]) for k in range(n)) if times else 0.0


def eta(voxels, workers, rates, factor=1.0):
    """Minutes for replay, both scoring passes and the other stages, for volumes of these voxel counts."""
    replay = rates["replay_overhead_s"] + factor * rates["replay_s_per_voxel"] * sum(voxels)
    score = 2 * makespan([rates["score_s_per_voxel"] * v for v in voxels], workers)
    other = rates["fixed_s"] + rates["other_s_per_voxel"] * sum(voxels)
    r = lambda s: round(s / 60, 1)  # noqa: E731
    return {"replay_min": r(replay), "scoring_min_two_label_versions": r(score), "other_stages_min": r(other),
            "total_min": r(replay + score + other)}


def measured_rates(inf, scores, timing, voxels_by_id, scorers):
    """Per-voxel rates of this run (the slowest volume for replay and scoring), for later ETAs."""
    rates = {"fixed_s": timing.get("setup", 0) + timing.get("package", 0), "scorers_in_parallel": scorers}
    vols = [v for v in inf.get("volumes", []) if v.get("shape") and v.get("seconds") is not None]
    if vols:
        rates["replay_s_per_voxel"] = max(v["seconds"] / math.prod(v["shape"]) for v in vols)
        rates["replay_overhead_s"] = round(max(0.0, timing.get("replay", 0) - (inf.get("seconds") or 0)), 1)
    sc = [(x["elapsed_seconds"], voxels_by_id[x["id"]]) for s in scores.values() for x in s["per_volume"]
          if x.get("elapsed_seconds") and voxels_by_id.get(x["id"])]
    if sc:
        rates["score_s_per_voxel"] = max(t / v for t, v in sc)
    if voxels_by_id:
        rates["other_s_per_voxel"] = sum(timing.get(k, 0) for k in ("data", "preflight", "inputs", "masks",
                                                                   "closed-labels")) / sum(voxels_by_id.values())
    return rates


# ------------------------------------------------------------------------------------------------------- preflight
def load_label(lab, np, tifffile, read_volume):
    """The label as the scorer reads it; if the scorer's reader fails, as tifffile reads it, with the reason."""
    try:
        return read_volume(lab), None
    except Exception as ex:  # e.g. a TIFF codec that PIL does not decode
        reason = f"scorer reader failed ({type(ex).__name__}: {ex}); read with tifffile"
    try:
        return np.asarray(tifffile.imread(lab)), reason
    except Exception as ex2:
        raise ValueError(f"{reason}, and tifffile failed too ({type(ex2).__name__}: {ex2})") from None


def cmd_preflight(a):
    """Read every label with the scorer's reader (scrollsurf.data.read_volume, PIL): it must be 3D, have the image's
    shape (TIFF header of the image, no pixel read) and only the values 0/1/2. A label that is not uint8 (the masks are
    uint8 and the scorer requires equal dtypes), or that the scorer's reader cannot decode while tifffile can, is written
    as a zlib uint8 copy to RUN/labels-u8, which must read back identically with the scorer's reader; the manifest then
    points to the copy. Writes RUN/manifests/raw.csv and RUN/preflight.json (with the memory check and an ETA from the
    real shapes); exit 1 if any volume fails."""
    import numpy as np
    import tifffile
    from scrollsurf.data import read_volume
    run = Path(a.out)
    (run / "manifests").mkdir(parents=True, exist_ok=True)
    rows, report, bad = [], [], []
    for r in read_rows(a.plan):
        cid, img, lab = r["id"], Path(r["image"]), Path(r["label"])
        e = {"id": cid}
        try:
            with tifffile.TiffFile(img) as t:
                ishape = tuple(int(s) for s in t.series[0].shape)
            g, reason = load_label(lab, np, tifffile, read_volume)
            vals = sorted(int(v) for v in np.unique(g))
            e.update(image_shape=list(ishape), label_shape=list(g.shape), label_dtype=str(g.dtype), label_values=vals)
            if g.ndim != 3 or tuple(g.shape) != ishape:
                raise ValueError(f"label shape {g.shape} != image shape {ishape}")
            if not set(vals) <= {0, 1, 2}:
                raise ValueError(f"label values {vals} outside 0/1/2")
            if reason is None and g.dtype != np.uint8:
                reason = f"dtype {g.dtype} (the masks are uint8 and the scorer requires equal dtypes)"
            if reason:
                dst = run / "labels-u8" / f"{cid}_lab.tif"
                dst.parent.mkdir(parents=True, exist_ok=True)
                u8 = g.astype(np.uint8)
                tifffile.imwrite(dst, u8, compression="zlib")
                back = read_volume(dst)
                if back.dtype != np.uint8 or back.shape != u8.shape or not np.array_equal(back, u8):
                    raise ValueError(f"the uint8 copy {dst} does not read back identically with the scorer's reader")
                e.update(converted_to_uint8=str(dst), conversion_reason=reason)
                lab = dst
        except Exception as ex:  # report every bad volume, not only the first
            e["error"] = f"{type(ex).__name__}: {ex}"
            bad.append(cid)
        report.append(e)
        rows.append({"id": cid, "scroll_id": r.get("scroll_id") or "organizer", "split": "val",
                     "image": str(img.resolve()), "label": str(lab.resolve())})
        print(f"preflight {cid}: {e.get('error', 'ok')} {e.get('label_shape', '')} {e.get('label_dtype', '')}"
              f"{' (uint8 copy: ' + e['conversion_reason'] + ')' if 'conversion_reason' in e else ''}", flush=True)
    write_rows(run / "manifests" / "raw.csv", rows)
    out = {"volumes": report, "failed": bad, "converted": [e["id"] for e in report if "converted_to_uint8" in e]}
    voxels = [math.prod(e["label_shape"]) for e in report if e.get("label_shape") and "error" not in e]
    if voxels and not bad:
        out["total_voxels"], out["largest_volume_voxels"] = sum(voxels), max(voxels)
        try:
            plan = worker_plan(max(voxels), a.workers, len(voxels), a.meminfo)
            out["memory"] = plan
            print("memory: " + plan_text(plan) + ("" if plan["fits"] else "  NOT ENOUGH MEMORY FOR ONE SCORER"))
            rates, source, factor = dict(RATES_DEFAULT), "default rates (4 Dec dry run; one model, no mirroring)", 1.0
            tr = rjson(a.test_record) if a.test_record and Path(a.test_record).is_file() else {}
            if all(k in tr.get("rates_measured", {}) for k in RATE_KEYS):
                rates, source = tr["rates_measured"], f"rates of this package's test run {a.test_record}"
            elif a.stage_json and Path(a.stage_json).is_file():
                rs = rjson(a.stage_json).get("recipe_summary", {})
                factor = max(1, len(rs.get("models") or [])) * (8 if rs.get("mirror") else 1)
                source += f" x {factor:g} ({len(rs.get('models') or [])} model(s), mirror {bool(rs.get('mirror'))})"
            e = eta(voxels, plan["use"], rates, factor)
            out["eta"] = {"source": source, "workers": plan["use"], **e}
            print(f"ETA: {e['total_min']} min (replay {e['replay_min']}, scoring {e['scoring_min_two_label_versions']} "
                  f"for both label versions with {plan['use']} scorers, other stages {e['other_stages_min']}) [{source}]")
            if e["replay_min"] > NOTEBOOK_MINUTES * 0.9:
                print(f"WARNING: replay ETA {e['replay_min']} min is near the notebook's {NOTEBOOK_MINUTES}-minute guard "
                      "(it turns mirroring off, then writes empty masks)")
        except (OSError, ValueError, KeyError) as ex:
            print(f"note: no memory check / ETA ({type(ex).__name__}: {ex})")
    wjson(run / "preflight.json", out)
    print(f"preflight: {len(report) - len(bad)} of {len(report)} ok" + (f"; FAILED: {' '.join(bad)}" if bad else ""))
    sys.exit(1 if bad else 0)


# --------------------------------------------------------------------------------------------------------- workers
def cmd_workers(a):
    pf = rjson(a.preflight)
    vox = [math.prod(v["label_shape"]) for v in pf["volumes"] if v.get("label_shape") and "error" not in v]
    if not vox:
        sys.exit(f"no label shapes in {a.preflight}")
    plan = worker_plan(max(vox), a.requested, len(vox), a.meminfo)
    wjson(a.out, plan)
    print("scoring with " + plan_text(plan), file=sys.stderr)
    if not plan["fits"]:
        sys.exit(f"one scorer process would need more than {MEM_HARD:.0%} of MemAvailable; the scorer is not started")
    print(plan["use"])


# ----------------------------------------------------------------------------------------------------------- split
def cmd_split(a):
    rows = read_rows(a.manifest)
    d, metric = Path(a.dir).absolute(), Path(a.metric).absolute()   # absolute: the links must resolve from any folder
    n = max(1, min(a.workers, len(rows)))
    cache = d.parent / "score-cache"      # shared by this run's workers only (receipts are keyed by file contents)
    cache.mkdir(parents=True, exist_ok=True)
    for k in range(n):
        w = d / f"metric-{k}"
        (w / "tmp").mkdir(parents=True)
        for name in ("venv", "vendor"):
            (w / name).symlink_to(metric / name, target_is_directory=True)
        (w / "score-cache").symlink_to(cache, target_is_directory=True)
        write_rows(w / "manifest.csv", rows[k::n])
        print(w)


# ----------------------------------------------------------------------------------------------------------- merge
def cmd_merge(a):
    rows = read_rows(a.manifest)
    parts = [rjson(p) for p in sorted(Path(a.dir).glob("metric-*/scores.json"))]
    if not parts:
        sys.exit("no worker output")
    keys = ("resources_sha256", "adapter_sha256", "native_extension_sha256")
    if len({tuple(p[k] for k in keys) for p in parts}) != 1:
        sys.exit("workers report different scorer builds")
    by_id = {v["id"]: v for p in parts for v in p["per_volume"]}
    missing = [r["id"] for r in rows if r["id"] not in by_id]
    if missing:
        sys.exit(f"not scored: {missing}")
    per = [by_id[r["id"]] for r in rows]
    merged = {k: parts[0][k] for k in ("evaluator", "resource_version", "resource_url", "resources_sha256", "parameters",
                                       "adapter_sha256", "native_extension_sha256", "topology_tiling", "split")}
    merged.update(labels=a.labels, manifest=str(Path(a.manifest).resolve()), workers=len(parts),
                  number_of_volumes=len(per), per_volume=per,
                  means={k: sum(v[k] for v in per) / len(per) for k in METRICS},
                  peak_rss_mib_per_worker=[p.get("process_peak_rss_mib") for p in parts])
    wjson(a.out, merged)
    m = merged["means"]
    print(f"{a.labels}: mean v15 {m['composite']:.6f} (topo {m['toposcore']:.4f}, sdice {m['surface_dice']:.4f}, "
          f"voi {m['voi_score']:.4f}) over {len(per)} volume(s)")


# ---------------------------------------------------------------------------------------------------- closed-check
def cmd_closed_check(a):
    import numpy as np
    import tifffile
    made = {r["id"]: r["label"] for r in read_rows(a.made)}
    shipped = {r["id"]: r["label"] for r in read_rows(a.shipped)}
    res = {}
    for cid, p in made.items():
        q = shipped.get(cid, "").replace("<home>/vesuvius-work", "/root/vesuvius-work")
        if not q or not Path(q).is_file():
            res[cid] = "not shipped"
            continue
        x, y = tifffile.imread(p), tifffile.imread(q)
        res[cid] = "identical" if (x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y)) else \
            f"DIFFERENT ({int((x != y).sum()) if x.shape == y.shape else 'shape'})"
    wjson(a.out, res)
    print("hole-filled labels vs shipped:", res)
    sys.exit(0 if all(v in ("identical", "not shipped") for v in res.values()) else 1)


# ------------------------------------------------------------------------------------------------------------- gpu
def cmd_gpu(a):
    """Samples: 'TS total_used_MiB | pid:MiB:tag pid:MiB:tag ...' (tag 'ours' = a process of this run: its session or
    its run folder in the command line)."""
    peak_ours, peak_total, base, n = 0, 0, None, 0
    for line in Path(a.samples).read_text().splitlines():
        if "|" not in line:
            continue
        head, apps = line.split("|", 1)
        parts = head.split()
        if len(parts) < 2:
            continue
        n += 1
        total = int(parts[1]) if parts[1].isdigit() else 0
        ours = sum(int(x.split(":")[1]) for x in apps.split() if x.count(":") >= 2 and x.split(":")[2] == "ours"
                   and x.split(":")[1].isdigit())
        if base is None:
            base = total
        peak_ours, peak_total = max(peak_ours, ours), max(peak_total, total)
    out = {"samples": n, "peak_replay_mib": peak_ours, "peak_gpu_total_mib": peak_total, "gpu_used_at_start_mib": base}
    wjson(a.out, out)
    print(out)


# -------------------------------------------------------------------------------------------------------- finalize
def cmd_finalize(a):
    run = Path(a.run)
    meta = rjson(run / "meta.json")
    rec = {"kind": "ext106 report-only scoring", **meta, "finished_utc": utc()}
    for name in ("stage", "data", "preflight", "gpu", "closed_check", "replay_check"):
        p = run / f"{name}.json"
        if p.is_file():
            rec[name] = rjson(p)
    rec["scorers"] = {lab: rjson(run / f"workers_{lab}.json") for lab in ("raw", "closed")
                      if (run / f"workers_{lab}.json").is_file()}
    inf = rjson(run / "out" / "inference.json") if (run / "out" / "inference.json").is_file() else {}
    rec["inference"] = {k: inf.get(k) for k in ("cases", "mirror_cases", "empty_fallbacks", "seconds")}
    timing = {}
    if (run / "timing.tsv").is_file():
        for ln in (run / "timing.tsv").read_text().splitlines():
            k, v = ln.split("\t")
            timing[k] = int(v)
    rec["timing_seconds"] = timing
    scores = {}
    for lab in ("raw", "closed"):
        p = run / f"scores_{lab}.json"
        if p.is_file():
            scores[lab] = rjson(p)
    rec["scorer"] = {k: next(iter(scores.values()))[k] for k in ("resources_sha256", "adapter_sha256",
                                                                 "native_extension_sha256", "parameters")} if scores else {}
    rec["means"] = {lab: s["means"] for lab, s in scores.items()}
    rec["number_of_volumes"] = {lab: s["number_of_volumes"] for lab, s in scores.items()}
    vols = {v["id"]: v for v in inf.get("volumes", [])}
    ids = [r["id"] for r in read_rows(run / "manifests" / "raw.csv")]
    table = []
    for cid in ids:
        row = {"id": cid}
        for lab, s in scores.items():
            v = next(x for x in s["per_volume"] if x["id"] == cid)
            for k in METRICS:
                row[f"{lab}_{k}"] = f"{v[k]:.6f}"
            row[f"{lab}_score_seconds"] = v.get("elapsed_seconds")
        iv = vols.get(cid, {})
        row.update(shape="x".join(map(str, iv.get("shape", []))), infer_seconds=iv.get("seconds"),
                   mirror=iv.get("mirror"), empty_fallback=iv.get("empty_fallback"))
        table.append(row)
    if table:
        write_rows(run / "scores.csv", table, list(table[0].keys()))
    warn = []
    rs = rec.get("stage", {}).get("recipe_summary", {})
    if inf:
        if rs.get("mirror") and inf.get("mirror_cases") != inf.get("cases"):
            warn.append(f"time guard switched mirroring off for {inf['cases'] - inf['mirror_cases']} volume(s)")
        if inf.get("empty_fallbacks"):
            warn.append(f"{inf['empty_fallbacks']} volume(s) got the EMPTY fallback mask (time guard)")
    if rec.get("preflight", {}).get("converted"):
        warn.append(f"labels converted to uint8 for: {' '.join(rec['preflight']['converted'])}")
    for lab, p in rec["scorers"].items():
        if p.get("use", 0) < p.get("requested", 0):
            warn.append(f"{lab}: {p['use']} scorer process(es) instead of {p['requested']} (memory cap)")
    voxels_by_id = {v["id"]: math.prod(v["label_shape"]) for v in rec.get("preflight", {}).get("volumes", [])
                    if v.get("label_shape")}
    scorers = max([p.get("use", 0) for p in rec["scorers"].values()] or [0]) or None
    rates = measured_rates(inf, scores, timing, voxels_by_id, scorers)
    rec["rates_measured"] = rates
    if rec.get("mode") == "test" and all(k in rates for k in RATE_KEYS) and voxels_by_id:
        # extrapolation to the 106 organizer volumes with this package's own measured rates; the largest test CT
        # (320^3, the organizer volumes' file sizes match it) is the proxy; real mode prints its ETA from the real shapes
        proxy = max(voxels_by_id.values())
        shape = next(v["label_shape"] for v in rec["preflight"]["volumes"] if math.prod(v.get("label_shape") or [0]) == proxy)
        w = meta.get("workers_for_106", 4)
        mirrored = bool(rs.get("mirror")) and bool(inf.get("cases")) and inf.get("mirror_cases") == inf.get("cases")
        est = {"proxy_ct_shape": shape, "volumes": 106, "workers": w, "package_mirrored_in_this_test": mirrored,
               "scorers_in_parallel_when_measured": scorers, **eta([proxy] * 106, w, rates)}
        if not mirrored:
            e8 = eta([proxy] * 106, w, rates, 8.0)
            est.update(replay_min_if_mirror_x8=e8["replay_min"], total_min_if_mirror_x8=e8["total_min"])
        est["note"] = (f"rates of this package on the slowest test CT; scoring measured with {scorers} scorer(s) in "
                       f"parallel ({w} at once may be slower per volume); add about 1 min per 10 volumes if the memory "
                       "cap lowers the scorer count")
        rec["estimate_106"] = est
    rec["warnings"] = warn
    # written before the seal: STATUS (complete only after the seal and its check) stays the authority
    rec["status"] = "finalized; the run is complete only if STATUS says complete (written after the seal)"
    wjson(run / "record.json", rec)
    lines = [f"ext106 {rec.get('mode')} run '{rec.get('label')}' (attempt {rec.get('attempt')}): {rec['started_utc']} -> {rec['finished_utc']}",
             f"package: stage {rec.get('stage', {}).get('stage')} archive sha256 {rec.get('stage', {}).get('archive_sha256')}",
             f"notebook: {rec.get('stage', {}).get('notebook_title')}",
             f"recipe: {json.dumps(rs)}",
             f"data: {json.dumps(rec.get('data', {}).get('summary', {}))}",
             f"inference: {json.dumps(rec['inference'])}; GPU: {json.dumps(rec.get('gpu', {}))}",
             "replay: the notebook process network-denied (audit hook of stage_private_sheet.py replay; its launch_sheet.py "
             "and inference subprocesses are not covered by the hook), no wheel install",
             f"scorers: {json.dumps({k: v.get('use') for k, v in rec['scorers'].items()})}",
             f"timing (s): {json.dumps(timing)}"]
    for lab, m in rec["means"].items():
        lines.append(f"MEAN {lab:6s} labels over {rec['number_of_volumes'][lab]} volumes: v15 {m['composite']:.6f}  "
                     f"topo {m['toposcore']:.6f}  sdice {m['surface_dice']:.6f}  voi {m['voi_score']:.6f}")
    if "estimate_106" in rec:
        lines.append(f"estimate for 106 volumes: {json.dumps(rec['estimate_106'])}")
    lines += [f"WARNING: {w}" for w in warn] or ["warnings: none"]
    lines.append("label value 2 = ignore: the scorer sets those voxels to background in BOTH prediction and label "
                 "before topology, surface Dice and VOI (topometrics.leaderboard, ignore_label=2)")
    lines.append("checksums: cd <this folder> && sha256sum -c RESULTS.sha256 (every pulled file except STATUS and "
                 "run.log); RESULTS_vm_only.sha256 lists the masks and label TIFFs kept on the VM")
    lines.append("status: this summary is written before the seal; the run is complete only if STATUS says complete "
                 "(written after the checksum lists verify)")
    (run / "SUMMARY.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ------------------------------------------------------------------------------------------------------------ seal
def classify(rel):
    """'results' (hashed in RESULTS.sha256 and pulled), 'vm' (hashed in RESULTS_vm_only.sha256, not pulled) or None
    (neither). Mirrors PULL_EXCLUDES: every 'results' file is copied by the laptop pull."""
    parts = rel.split("/")
    dirs, name = parts[:-1], parts[-1]
    if any(d in SKIP_DIRS for d in dirs) or name.endswith(".part"):
        return None
    if dirs and dirs[0] in VM_ONLY_TOP:
        return "vm"
    if "masks" in dirs:            # the notebook's out/masks (removed when the replay ends; never pulled)
        return None
    if dirs == ["labels-closed"] and name.endswith(".tif"):
        return "vm"
    if not dirs and name in LIVE_FILES:
        return None
    return "results"


def run_files(run):
    """(relative path, path) of every regular file; linked folders (venv, vendor, cache) are not entered."""
    run = str(run)
    for root, dirs, files in os.walk(run):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(files):
            p = os.path.join(root, name)
            if os.path.islink(p) or not os.path.isfile(p):
                continue
            yield os.path.relpath(p, run).replace(os.sep, "/"), p


def write_sums(run, name, rels):
    lines = []
    for rel in sorted(rels):
        if "\n" in rel or "\\" in rel:
            sys.exit(f"unexpected file name {rel!r}")
        lines.append(f"{sha256(Path(run) / rel)}  {rel}\n")
    wtext(Path(run) / name, "".join(lines))
    return len(lines)


def check_sums(run, name):
    bad = []
    for ln in (Path(run) / name).read_text(encoding="utf-8").splitlines():
        h, rel = ln.split("  ", 1)
        p = Path(run) / rel
        if not p.is_file() or sha256(p) != h:
            bad.append(rel)
    return bad


def cmd_seal(a):
    run = Path(a.run)
    vm, res = [], set()
    for rel, _ in run_files(run):
        c = classify(rel)
        if c == "vm":
            vm.append(rel)
        elif c == "results":
            res.add(rel)
    n_vm = write_sums(run, "RESULTS_vm_only.sha256", vm)        # first: it is itself listed in RESULTS.sha256
    n = write_sums(run, "RESULTS.sha256", res | {"RESULTS_vm_only.sha256"})
    bad = check_sums(run, "RESULTS.sha256") + check_sums(run, "RESULTS_vm_only.sha256")
    if bad:
        sys.exit(f"seal: files changed while hashing: {bad}")
    print(f"seal: RESULTS.sha256 lists {n} files (relative paths; all pulled files except STATUS and run.log), "
          f"RESULTS_vm_only.sha256 lists {n_vm} files kept on the VM")


def cmd_pull_excludes(_a):
    print("\n".join(f"--exclude={p}" for p in PULL_EXCLUDES))


# ----------------------------------------------------------------------------------------------------------- state
def proc_stat(pid):
    """state, ppid, session and start time (clock ticks after boot) of a process, or None."""
    try:
        data = Path(f"/proc/{pid}/stat").read_text()
        rest = data[data.rindex(")") + 2:].split()
        return {"state": rest[0], "ppid": rest[1], "session": rest[3], "start": rest[19]}
    except (OSError, ValueError, IndexError):
        return None


def liveness(run):
    """('alive' | 'gone' | 'nopid', why). Alive: the runner of RUN/PID (same boot, same start time) or any other
    process of its session (e.g. a replay whose runner died) exists."""
    try:
        pid, boot, start, sid = (run / "PID").read_text().split()[:4]
    except (OSError, ValueError):
        return "nopid", "no PID file"
    try:
        now_boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        now_boot = ""
    if boot != now_boot:
        return "gone", f"runner pid {pid} belongs to an earlier boot"
    s = proc_stat(pid)
    if s and s["state"] != "Z" and s["start"] == start:
        return "alive", f"runner pid {pid}"
    others = []
    for d in os.listdir("/proc"):
        if d.isdigit() and d != pid:
            t = proc_stat(d)
            if t and t["session"] == sid and t["state"] != "Z":
                others.append(d)
    if others:
        return "alive", f"runner pid {pid} gone, {len(others)} process(es) of its session alive: {' '.join(sorted(others)[:5])}"
    return "gone", f"runner pid {pid} gone"


def newest_change(run):
    newest = os.stat(run).st_mtime
    for root, dirs, files in os.walk(str(run)):
        dirs[:] = [d for d in dirs if d != "in"]
        for name in files:
            try:
                newest = max(newest, os.lstat(os.path.join(root, name)).st_mtime)
            except OSError:
                pass
    return newest


def count_rows(path):
    try:
        return max(0, len(Path(path).read_text().splitlines()) - 1)
    except OSError:
        return 0


def progress(run, st):
    total = count_rows(run / "in" / "comp" / "test.csv") or count_rows(run / "manifests" / "raw.csv")
    of = f"/{total}" if total else ""
    om = run / "out" / "masks"
    if om.is_dir():   # the inference writes tmp*.tif first and renames it to <id>.tif
        n = sum(1 for p in om.iterdir() if p.name.endswith(".tif") and not p.name.startswith("tmp"))
        return f"masks written: {n}{of}"
    m = re.match(r"running score-(raw|closed)\b", st)
    if m:
        done = 0
        for log in sorted((run / "score" / m.group(1)).glob("metric-*/evaluate.log")):
            done += sum(1 for ln in log.read_text(errors="replace").splitlines()
                        if re.search(r": -?\d+\.\d+ \((computed|cached)\)$", ln))
        return f"volumes scored ({m.group(1)}): {done}{of}"
    return ""


def cmd_state(a):
    run = Path(a.run)
    if not run.is_dir():
        print("missing")
        print("")
        print("nopid age=-1 no such folder")
        return
    try:
        st = (run / "STATUS").read_text(encoding="utf-8", errors="replace").strip().splitlines()[0].strip()
    except (OSError, IndexError):
        st = ""
    st = st or "starting"
    live, why = liveness(run)
    age = int(time.time() - newest_change(run))
    if a.mark_dead and not st.startswith(("complete", "failed")) and live != "alive" and age >= a.dead_after:
        words = st.split()
        stage = words[1] if words[0] == "running" and len(words) > 1 else "start"
        st = (f"failed {stage}: VM process gone ({why}; no file changed for {age // 60} min; marked {utc()} by the "
              "laptop driver)")
        wtext(run / "STATUS", st + "\n")
        with open(run / "run.log", "a", encoding="utf-8") as f:
            f.write(f"== {time.strftime('%H:%M:%SZ', time.gmtime())} {st}\n")
    print(st)
    print("" if st.startswith(("complete", "failed")) else progress(run, st))
    print(f"{live} age={age} {why}")


# --------------------------------------------------------------------------------------------------------- compare
def cmd_compare(a):
    v, l = rjson(a.vm), rjson(a.laptop)
    lv = {x["id"]: x for x in l["per_volume"]}
    worst, lines, ok = 0.0, [], True
    for x in v["per_volume"]:
        y = lv.get(x["id"])
        if y is None:
            lines.append(f"{x['id']}: missing on the laptop")
            ok = False
            continue
        d = max(abs(x[k] - y[k]) for k in METRICS)
        worst = max(worst, d)
        lines.append(f"{x['id']}: VM {x['composite']:.9f} laptop {y['composite']:.9f} max|diff| over 4 metrics {d:.3e}")
        ok &= d <= a.tol
    lines.append(f"{'MATCH' if ok else 'MISMATCH'} (tolerance {a.tol:g}; worst {worst:.3e}); scorer builds: VM native "
                 f"{v['native_extension_sha256'][:12]} laptop {l['native_extension_sha256'][:12]}; resources "
                 f"{'same' if v['resources_sha256'] == l['resources_sha256'] else 'DIFFERENT'}; adapter "
                 f"{'same' if v['adapter_sha256'] == l['adapter_sha256'] else 'DIFFERENT'}")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    x = s.add_parser("stage-info"); x.add_argument("--stage", required=True); x.add_argument("--laptop-handoff")
    x = s.add_parser("preflight"); x.add_argument("--plan", required=True); x.add_argument("--out", required=True)
    x.add_argument("--stage-json"); x.add_argument("--workers", type=int, default=4); x.add_argument("--test-record")
    x.add_argument("--meminfo", default="/proc/meminfo")
    x = s.add_parser("workers"); x.add_argument("--preflight", required=True); x.add_argument("--requested", type=int, required=True)
    x.add_argument("--out", required=True); x.add_argument("--meminfo", default="/proc/meminfo")
    x = s.add_parser("split"); x.add_argument("--manifest", required=True); x.add_argument("--workers", type=int, default=4)
    x.add_argument("--dir", required=True); x.add_argument("--metric", required=True)
    x = s.add_parser("merge"); x.add_argument("--manifest", required=True); x.add_argument("--dir", required=True)
    x.add_argument("--labels", required=True); x.add_argument("--out", required=True)
    x = s.add_parser("closed-check"); x.add_argument("--made", required=True); x.add_argument("--shipped", required=True)
    x.add_argument("--out", required=True)
    x = s.add_parser("gpu"); x.add_argument("--samples", required=True); x.add_argument("--out", required=True)
    x = s.add_parser("finalize"); x.add_argument("--run", required=True)
    x = s.add_parser("seal"); x.add_argument("--run", required=True)
    x = s.add_parser("state"); x.add_argument("--run", required=True); x.add_argument("--dead-after", type=int, default=600)
    x.add_argument("--mark-dead", action="store_true")
    s.add_parser("pull-excludes")
    x = s.add_parser("compare"); x.add_argument("--vm", required=True); x.add_argument("--laptop", required=True)
    x.add_argument("--tol", type=float, default=1e-6)
    a = p.parse_args()
    {"stage-info": cmd_stage_info, "preflight": cmd_preflight, "workers": cmd_workers, "split": cmd_split,
     "merge": cmd_merge, "closed-check": cmd_closed_check, "gpu": cmd_gpu, "finalize": cmd_finalize,
     "seal": cmd_seal, "state": cmd_state, "pull-excludes": cmd_pull_excludes, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
