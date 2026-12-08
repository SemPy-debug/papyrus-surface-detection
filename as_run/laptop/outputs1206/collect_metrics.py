#!/usr/bin/env python3
"""collect_metrics.py OUT_DIR [--write] [--p4-kaggle ID,NOTEBOOK,DATE_UTC,PUBLIC,PRIVATE,RANK] - per-volume official v15 metrics of every package's deployed validation masks
(22 validation CTs; raw, hole-filled and sheet-wise labels), the 106 external organiser volumes (report-only), and the
Kaggle submissions, as CSV and markdown tables.

Sources (all on the laptop, pulled from the VM):
  P1 p1all-1205  vm-results/testkit-1205b/out            test kit of 5 Dec (raw, hole-filled)
  P2 p1-1205     vm-results/outputs1206/p1-1205          test kit of 6 Dec (raw, hole-filled)
  P4 p4-1206     vm-results/outputs1206/p4-1206          test kit of 6 Dec (raw, hole-filled)
  P3 p3-1205     vm-results/outputs1206/p3-1205          test kit of 6 Dec (raw, hole-filled; in-sample on all 22)
  sheet-wise     vm-results/outputs1206/sheetwise/<label>/scores_sheet-wise.json
  external       <project-drive>/runs/ext106/<label>/scores.csv (report-only)
  sealed reserve <project-drive>/runs/sealed7/<label>/results.csv (7 CTs of scroll 44430, opened once on 5 Dec)
In-sample volumes are flagged: P1 on the 13 CTs of scroll 53997 (its 192^3 member ft192all was trained on them), P3 on
all 22 (ft786 was trained on all public volumes). P2 and P4 are out of sample on all 22.
Writes OUT_DIR/validation_per_volume.csv, validation_summary.csv, validation_summary.md, per_volume_<labels>.md (one
v15 column per package), testkit_verdicts.csv (each package's reproduction check), sealed_reserve_*.csv,
ext106_per_volume.csv, ext106_summary.csv, kaggle_submissions.csv. Dry run without --write (prints the summary table).
"""
import csv
import json
import sys
from pathlib import Path

W = Path.home() / "vesuvius-work"
EXT = Path("<project-drive>/runs/ext106")
SEAL = Path("<project-drive>/runs/sealed7")
PKG = [  # name, label, test-kit folder, in-sample rule, description
    ("P1", "p1all-1205", W / "vm-results/testkit-1205b/out", lambda s: s == "53997",
     "128³ avg5_128 (fold 1) + 192³ ft192all wise50 (fold 2); submitted, headline"),
    ("P2", "p1-1205", W / "vm-results/outputs1206/p1-1205", lambda s: False,
     "128³ avg5_128 (fold 1) + 192³ ft192 wise50 (fold 1); submitted"),
    ("P4", "p4-1206", W / "vm-results/outputs1206/p4-1206", lambda s: False,
     "128³ avg5_128 (fold 1) + 256³ ft256 wise50 (fold 1); {P4_STATUS}"),
    ("P3", "p3-1205", W / "vm-results/outputs1206/p3-1205", lambda s: True,
     "128³ avg5_128 (fold 1) + 192³ ft786 wise50 (fold 3); built, not submitted"),
]
EXT_RUNS = [("P1", "p1all-1205"), ("P2", "p1-1205"), ("P4", "p4-1206"), ("P3", "p3-1205"), ("M7 (reference)", "m7only-1204b")]
SEAL_RUNS = [("P1", "p1all-1205", "no"), ("P2", "p1-1205", "no"), ("M7 (reference)", "m7only-1204b", "yes")]
KAGGLE = [  # package, submission, notebook, date (UTC), public, private, rank equivalent of 1,391
    ("P1", "59388870", "seraphimamvrazis/papyrus-surface-detection-p1all2 v1", "2026-12-05 11:35", "0.58107", "0.61368", "11"),
    ("P2", "59391908", "seraphimamvrazis/papyrus-surface-detection-p1f v1", "2026-12-05 13:00", "0.57989", "0.61270", "13"),
]
METRICS = ["composite", "toposcore", "surface_dice", "voi_score"]
EXTRA = ["voi_split", "voi_merge"]


def per_volume(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    return d["per_volume"], d.get("labels")


def main():
    argv = sys.argv[1:]
    p4k = None
    if "--p4-kaggle" in argv:
        i = argv.index("--p4-kaggle")
        p4k = argv[i + 1].split(",")
        assert len(p4k) == 6, "--p4-kaggle ID,NOTEBOOK,DATE_UTC,PUBLIC,PRIVATE,RANK"
        del argv[i:i + 2]
        KAGGLE.append(("P4", *p4k))
    status = f"submitted {int(p4k[2][8:10])} Dec" if p4k else "built, not submitted"   # DATE_UTC = YYYY-MM-DD HH:MM
    for i, row in enumerate(PKG):   # package 4's status follows --p4-kaggle
        if row[0] == "P4":
            PKG[i] = (*row[:4], row[4].replace("{P4_STATUS}", status))
    args = [a for a in argv if a != "--write"]
    write = "--write" in argv
    out = Path(args[0]) if args else W / "delivery-stage/metrics"
    rows, missing = [], []
    for name, label, folder, insample, _ in PKG:
        files = [("raw", folder / "scores_raw.json"), ("hole-filled", folder / "scores_hole-filled.json"),
                 ("sheet-wise", W / f"vm-results/outputs1206/sheetwise/{label}/scores_sheet-wise.json")]
        for lab, f in files:
            if not f.is_file():
                missing.append(f"{name} {lab}: {f}")
                continue
            vols, got = per_volume(f)
            assert got in (None, lab), (f, got, lab)
            assert len(vols) == 22, (f, len(vols))
            for v in vols:
                b = v.get("topology_by_dimension", {})
                rows.append({"package": name, "package_label": label, "id": v["id"], "scroll_id": v["scroll_id"],
                             "labels": lab, **{k: f"{float(v[k]):.6f}" for k in METRICS + EXTRA if k in v},
                             **{f"b{d}_{w}": b.get(str(d), {}).get(w, "") for d in range(3)
                                for w in ("predicted", "truth", "matched")},
                             "in_sample": "yes" if insample(str(v["scroll_id"])) else "no"})
    summ = []
    for name, label, _, insample, desc in PKG:
        for lab in ("hole-filled", "raw", "sheet-wise"):
            sel = [r for r in rows if r["package"] == name and r["labels"] == lab]
            if not sel:
                continue
            for subset, f in (("all 22", lambda r: True), ("scroll 53997 (13)", lambda r: r["scroll_id"] == "53997"),
                              ("scroll 44430 (9)", lambda r: r["scroll_id"] == "44430"),
                              ("out of sample", lambda r: r["in_sample"] == "no")):
                s = [r for r in sel if f(r)]
                if not s:
                    continue
                m = {k: sum(float(r[k]) for r in s) / len(s) for k in METRICS}
                ins = sum(r["in_sample"] == "yes" for r in s)
                summ.append({"package": name, "package_label": label, "labels": lab, "subset": subset, "n": len(s),
                             "in_sample_volumes": ins, **{k: f"{m[k]:.4f}" for k in METRICS}})
    md = ["| Package | Labels | All 22 | Scroll 53997 (13) | Scroll 44430 (9) | Out-of-sample volumes |",
          "| --- | --- | --- | --- | --- | --- |"]
    for name, label, _, _, desc in PKG:
        for lab in ("hole-filled", "raw", "sheet-wise"):
            cells = {}
            for r in summ:
                if r["package"] == name and r["labels"] == lab:
                    star = "*" if r["in_sample_volumes"] else ""
                    cells[r["subset"]] = f"{r['composite']}{star}" if r["subset"] != "out of sample" else \
                        f"{r['composite']} (n={r['n']})"
            if cells:
                md.append(f"| {name} `{label}` | {lab} | {cells.get('all 22', '–')} | {cells.get('scroll 53997 (13)', '–')} | "
                          f"{cells.get('scroll 44430 (9)', '–')} | {cells.get('out of sample', 'none')} |")
    md.append("")
    md.append("Official v15 means of the deployed masks (test kit: the Kaggle notebook's inference module with the package's "
              "weights, tiles, mirroring, fusion and frozen post-processing). * includes in-sample volumes (P1: the 13 of "
              "scroll 53997; P3: all 22).")
    ext, esum = [], []
    for name, label in EXT_RUNS:
        f = EXT / label / "scores.csv"
        st = EXT / label / "STATUS"
        if not f.is_file() or not st.is_file() or not st.read_text().startswith("complete"):
            missing.append(f"ext106 {label}: not complete")
            continue
        r = list(csv.DictReader(open(f)))
        assert len(r) == 106, (label, len(r))
        for v in r:
            for lab, pre in (("raw", "raw_"), ("hole-filled", "closed_")):
                ext.append({"package": name, "package_label": label, "id": v["id"], "labels": lab,
                            **{k: v[pre + k] for k in METRICS}, "mirror": v.get("mirror", ""),
                            "empty_fallback": v.get("empty_fallback", "")})
        for lab in ("raw", "hole-filled"):
            s = [x for x in ext if x["package_label"] == label and x["labels"] == lab]
            esum.append({"package": name, "package_label": label, "labels": lab, "n": len(s),
                         **{k: f"{sum(float(x[k]) for x in s) / len(s):.4f}" for k in METRICS}})
    seal, ssum = [], []
    for name, label, ins in SEAL_RUNS:
        f = SEAL / label / "results.csv"
        if not f.is_file():
            missing.append(f"sealed reserve {label}: no results.csv")
            continue
        r = [v for v in csv.DictReader(open(f)) if v["id"] != "mean"]
        assert len(r) == 7, (label, len(r))
        for v in r:
            for lab, pre in (("raw", "raw_"), ("hole-filled", "closed_")):
                seal.append({"package": name, "package_label": label, "id": v["id"], "scroll_id": v["scroll_id"],
                             "labels": lab, "composite": v[pre + "v15"], "toposcore": v[pre + "topo"],
                             "surface_dice": v[pre + "sdice"], "voi_score": v[pre + "voi"], "in_sample": ins})
        for lab in ("raw", "hole-filled"):
            s = [x for x in seal if x["package_label"] == label and x["labels"] == lab]
            ssum.append({"package": name, "package_label": label, "labels": lab, "n": len(s), "in_sample": ins,
                         **{k: f"{sum(float(x[k]) for x in s) / len(s):.4f}" for k in METRICS}})
    tk = []
    for name, label, folder, insample, _ in PKG:
        s, inf = folder / "summary.json", folder / "inference.json"
        if not s.is_file():
            continue
        d = json.loads(s.read_text(encoding="utf-8"))
        i = json.loads(inf.read_text(encoding="utf-8")) if inf.is_file() else {}
        vols = i.get("volumes", [])
        tk.append({"package": name, "package_label": label, "verdict": d.get("verdict"),
                   "comparisons": d.get("comparisons", ""), "outside_tolerance": d.get("outside_tolerance", ""),
                   "tolerance": d.get("tolerance", ""), "expected": d.get("expected", ""),
                   "hole_filled_v15": f"{d['means']['hole-filled']['composite']:.6f}" if d.get("means") else "",
                   "raw_v15": f"{d['means']['raw']['composite']:.6f}" if d.get("means") else "",
                   "cases": i.get("cases", ""), "mirror_cases": i.get("mirror_cases", ""),
                   "empty_fallbacks": i.get("empty_fallbacks", ""), "inference_seconds": i.get("seconds", ""),
                   "max_seconds_per_volume": max((v["seconds"] for v in vols), default="")})
    pv_md = {}
    for lab in ("hole-filled", "raw", "sheet-wise"):
        cols = [(n, l) for n, l, *_ in PKG if any(r["package"] == n and r["labels"] == lab for r in rows)]
        if not cols:
            continue
        mark = {"P1": "P1*", "P3": "P3†"}
        lines = ["| Volume | Scroll | " + " | ".join(mark.get(n, n) for n, _ in cols) + " |",
                 "| --- | --- | " + " | ".join("---" for _ in cols) + " |"]
        ids = list(dict.fromkeys((r["id"], r["scroll_id"]) for r in rows if r["labels"] == lab))
        ids.sort(key=lambda x: (x[1] != "53997", x[0]))
        val = {(r["package"], r["id"]): float(r["composite"]) for r in rows if r["labels"] == lab}
        for vid, sc in ids:
            lines.append(f"| {vid} | {sc} | " + " | ".join(f"{val[(n, vid)]:.4f}" if (n, vid) in val else "–"
                                                          for n, _ in cols) + " |")
        for sub, f in (("mean, scroll 53997", lambda s: s == "53997"), ("mean, scroll 44430", lambda s: s == "44430"),
                       ("mean, all 22", lambda s: True)):
            cells = []
            for n, _ in cols:
                xs = [val[(n, v)] for v, s in ids if f(s) and (n, v) in val]
                cells.append(f"**{sum(xs) / len(xs):.4f}**" if xs else "–")
            lines.append(f"| {sub} | | " + " | ".join(cells) + " |")
        pv_md[lab] = lines
    print("\n".join(md))
    for r in tk:
        print("testkit:", r["package"], r["verdict"], f"{r['outside_tolerance']} of {r['comparisons']} outside",
              "hole-filled", r["hole_filled_v15"], "raw", r["raw_v15"], "inference s", r["inference_seconds"])
    for m in missing:
        print("missing:", m)
    if not write:
        print("dry run")
        return
    out.mkdir(parents=True, exist_ok=True)
    def wcsv(name, data):
        if not data:
            return
        keys = list(dict.fromkeys(k for r in data for k in r))
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    wcsv("validation_per_volume.csv", rows)
    wcsv("validation_summary.csv", summ)
    (out / "validation_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    wcsv("testkit_verdicts.csv", tk)
    for lab, lines in pv_md.items():
        (out / f"per_volume_{lab}.md").write_text("\n".join(lines) + "\n\n\\* Package 1 includes the 13 volumes of "
                                                 "scroll 53997, on which its 192³ member was trained (in-sample); † "
                                                 "package 3 was trained on all 22 volumes (training check only).\n",
                                                 encoding="utf-8")
    wcsv("sealed_reserve_per_volume.csv", seal)
    wcsv("sealed_reserve_summary.csv", ssum)
    wcsv("ext106_per_volume.csv", ext)
    wcsv("ext106_summary.csv", esum)
    wcsv("kaggle_submissions.csv", [dict(zip(("package", "submission", "notebook", "date_utc", "public", "private",
                                              "rank_equivalent_of_1391"), k)) for k in KAGGLE])
    print("written to", out)


if __name__ == "__main__":
    main()
