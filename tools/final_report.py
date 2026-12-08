"""Collect the final run's evidence into one report directory.

Reads the nnU-Net training logs, the periodic validation lines (EVAL/EVAL2 in arms.txt) and the scored
post-processing variants (variants.txt). Writes CSV tables, two PNG figures and a short markdown summary.
It only reads logs, so it can be rerun at any time; every number in the summary comes from those files.

    python tools/final_report.py --work $WORK_DIR --out reports/final
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

EPOCH = re.compile(r": Epoch (\d+) *$")
FIELDS = {
    "lr": re.compile(r"Current learning rate: ([0-9.e-]+)"),
    "train_loss": re.compile(r"train_loss (-?[0-9.]+)"),
    "val_loss": re.compile(r"val_loss (-?[0-9.]+)"),
    "pseudo_dice": re.compile(r"Pseudo dice \[(?:np\.float32\()?([0-9.]+)"),
    "epoch_s": re.compile(r"Epoch time: ([0-9.]+) s"),
}
EVAL = re.compile(r"^(\S+) (EVAL2?) (\S+) ep(\d+) .*?v15 ([0-9.]+) topo ([0-9.]+) sdice ([0-9.]+) voi ([0-9.]+)")
PR = re.compile(r"P ([0-9.]+) R ([0-9.]+) Dice ([0-9.]+)")


def training_curve(run_dir: Path) -> list[dict]:
    """One row per completed epoch; a later log (after a resume) overrides an earlier one."""
    rows: dict[int, dict] = {}
    for log in sorted(run_dir.glob("training_log_*.txt")):
        cur = None
        for line in log.read_text(errors="replace").splitlines():
            m = EPOCH.search(line)
            if m:
                cur = {"epoch": int(m.group(1))}
                continue
            if cur is None:
                continue
            for k, rx in FIELDS.items():
                f = rx.search(line)
                if f:
                    cur[k] = float(f.group(1))
            if "epoch_s" in cur:
                rows[cur["epoch"]] = cur
                cur = None
    return [rows[k] for k in sorted(rows)]


def evaluations(arms: Path, run: str = "final") -> list[dict]:
    out = []
    for line in arms.read_text(errors="replace").splitlines():
        m = EVAL.match(line)
        if not m or m.group(3) != run:
            continue
        row = {"time": m.group(1), "kind": m.group(2), "epoch": int(m.group(4)), "v15": float(m.group(5)),
               "topo": float(m.group(6)), "sdice": float(m.group(7)), "voi": float(m.group(8))}
        p = PR.search(line)
        if p:
            row.update(precision=float(p.group(1)), recall=float(p.group(2)), dice=float(p.group(3)))
        out.append(row)
    return out


def variants(path: Path) -> list[dict]:
    """Latest score per (probability set, variant name); lines without a score are skipped."""
    best: dict[tuple, dict] = {}
    for line in path.read_text(errors="replace").splitlines():
        if " VARIANT " not in line or "{" not in line:
            continue
        head, body = line[:line.index("{")].split(), line[line.index("{"):]
        try:
            d = json.loads(body)
        except json.JSONDecodeError:
            continue
        cfg = json.loads(d["config"]) if isinstance(d.get("config"), str) else d.get("config", {})
        key = (head[-2], head[-1])
        best[key] = {"time": head[0], "set": head[-2], "variant": head[-1], "n": d.get("n"), "v15": d["mean"], "min": d.get("min"),
                     "topo": d["topo"], "sdice": d["sdice"], "voi": d["voi"], "config": json.dumps(cfg, sort_keys=True)}
    return sorted(best.values(), key=lambda r: -r["v15"])


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def figures(curve: list[dict], evals: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if curve:
        ep = [r["epoch"] for r in curve]
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
        ax[0].plot(ep, [r.get("train_loss") for r in curve], lw=1, label="train loss", color="#2b6cb0")
        ax[0].plot(ep, [r.get("val_loss") for r in curve], lw=1, label="validation loss", color="#c05621")
        ax[0].set_xlabel("epoch")
        ax[0].set_ylabel("CE + Dice loss")
        ax[0].legend(frameon=False)
        pd = [r.get("pseudo_dice") for r in curve]
        ax[1].plot(ep, pd, lw=0.6, color="#9ae6b4", label="pseudo-Dice (per epoch)")
        k = 20
        if len(pd) >= k:
            ma = [sum(pd[i - k + 1:i + 1]) / k for i in range(k - 1, len(pd))]
            ax[1].plot(ep[k - 1:], ma, lw=1.6, color="#2f855a", label=f"{k}-epoch mean")
        ax[1].legend(frameon=False, loc="upper left")
        ax[1].set_xlabel("epoch")
        ax[1].set_ylabel("nnU-Net pseudo-Dice")
        if evals:
            ax2 = ax[1].twinx()
            for kind, color in (("EVAL", "#6b46c1"), ("EVAL2", "#b83280")):
                pts = sorted((r["epoch"], r["v15"]) for r in evals if r["kind"] == kind)
                if pts:
                    ax2.plot(*zip(*pts), "o-", ms=3, lw=1, color=color,
                             label="v15, 4 val CTs" + (" + majority x6" if kind == "EVAL2" else ""))
            ax2.set_ylabel("official v15")
            ax2.legend(frameon=False, loc="lower right")
        fig.savefig(out / "training.png", dpi=160)
        plt.close(fig)


def tuning(tune_dir: Path | None) -> dict | None:
    """Best configuration, greedy history and per-volume scores of a tune_postprocess run."""
    if not tune_dir or not (tune_dir / "report.json").exists():
        return None
    rep = json.loads((tune_dir / "report.json").read_text())
    per = rep.get("per_case_best", {})
    rows = [{"id": cid, "v15": s["composite"], "topo": s["toposcore"], "sdice": s["surface_dice"], "voi": s["voi_score"]}
            for cid, s in sorted(per.items())] if isinstance(per, dict) else []
    return {"history": rep.get("history", []), "per_volume": rows,
            "best": json.loads((tune_dir / "best.json").read_text()) if (tune_dir / "best.json").exists() else None}


def summary(curve, evals, var, out: Path, tune: dict | None = None) -> None:
    lines = ["# Final run evidence", ""]
    if tune:
        lines += ["## Post-processing selected on our model", ""]
        for h in tune["history"]:
            lines.append(f"- {h['stage']}: v15 {h['mean']:.4f}")
        if tune["per_volume"]:
            lines += ["", "| Volume | v15 | TopoScore | Surface Dice | VOI |", "| --- | ---: | ---: | ---: | ---: |"]
            lines += [f"| {r['id']} | {r['v15']:.4f} | {r['topo']:.4f} | {r['sdice']:.4f} | {r['voi']:.4f} |"
                      for r in tune["per_volume"]]
        lines.append("")
    if curve:
        last = curve[-1]
        secs = [r["epoch_s"] for r in curve[-20:]]
        lines += [f"- Training: {len(curve)} epochs logged, last epoch {last['epoch']}, "
                  f"pseudo-Dice {last.get('pseudo_dice', float('nan')):.4f}, "
                  f"median epoch time {sorted(secs)[len(secs) // 2]:.1f} s over the last {len(secs)}."]
    for r in evals:
        lines.append(f"- {r['kind']} epoch {r['epoch']}: v15 {r['v15']:.4f} (topo {r['topo']:.3f}, "
                     f"surface Dice {r['sdice']:.3f}, VOI {r['voi']:.3f})")
    if var:
        lines += ["", "## Post-processing variants (official scorer)", "",
                  "| Probabilities | Variant | Volumes | v15 | TopoScore | Surface Dice | VOI |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        lines += [f"| {r['set']} | {r['variant']} | {r['n'] if r.get('n') else '?'} | {r['v15']:.4f} | {r['topo']:.4f} | "
                  f"{r['sdice']:.4f} | {r['voi']:.4f} |" for r in var]
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", type=Path, default=Path(os.environ.get("WORK_DIR") or Path.home() / "vesuvius-work"))
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("reports/final"))
    ap.add_argument("--tune-dir", type=Path, default=None, help="a tune_postprocess output folder, e.g. post/final128_tta_v3")
    args = ap.parse_args()
    run_dir = args.run_dir or (args.work / "results-final/Dataset701_Papyrus/"
                               "nnUNetTrainerSheetSSL__SheetPlans__3d_fullres/fold_1")
    args.out.mkdir(parents=True, exist_ok=True)
    curve = training_curve(run_dir)
    evals = evaluations(args.work / "logs/arms.txt")
    var = variants(args.work / "logs/variants.txt")
    write_csv(curve, args.out / "training_curve.csv")
    write_csv(evals, args.out / "validation_evals.csv")
    write_csv(var, args.out / "postprocess_variants.csv")
    tune = tuning(args.tune_dir)
    if tune:
        write_csv(tune["per_volume"], args.out / "final_per_volume.csv")
    figures(curve, evals, args.out)
    summary(curve, evals, var, args.out, tune)
    print(json.dumps({"epochs": len(curve), "evals": len(evals), "variants": len(var), "out": str(args.out)}))


if __name__ == "__main__":
    main()
