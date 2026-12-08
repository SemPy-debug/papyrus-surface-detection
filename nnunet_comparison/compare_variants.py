"""Compare inference variants scored with score_fixed (same post-processing, same volumes) against a baseline.

    python -m nnunet_comparison.compare_variants BASE=base.json TTA=tta.json AVG5=avg5.json [--min-gain 0.001]

Each JSON file holds score_fixed's printed summary (the last line is used: mean, topo, sdice, voi, per_case).
For every variant it prints the mean, the paired per-volume change against the first (baseline) entry, the
better/worse counts, the mean change without its largest single-volume change, and whether the robust rule of
tune_postprocess (the rule used to select post-processing) accepts it. Variants are inference choices such as
mirroring, tile overlap, padding, weight-averaged checkpoints or probability ensembles. A variant whose
score file is missing or empty (its prediction or scoring failed) is listed as unavailable and skipped;
only a missing baseline ends the comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from nnunet_comparison.tune_postprocess import robust_accept


def load(path: Path) -> dict:
    s = json.loads(Path(path).read_text().strip().splitlines()[-1])
    if not isinstance(s, dict) or not s.get("per_case"):
        raise ValueError("no per-volume scores")
    return s


def try_load(path: Path) -> tuple[dict | None, str | None]:
    """(summary, None), or (None, reason) when the file is missing, empty or not a score summary: a candidate
    whose prediction or scoring failed is reported and skipped instead of ending the whole comparison."""
    try:
        return load(path), None
    except (OSError, IndexError, ValueError) as error:
        return None, f"{type(error).__name__}: {error}"[:160]


def paired_cases(base: dict, other: dict) -> dict:
    ids = sorted(set(base) & set(other))
    if not ids:
        raise ValueError("no volumes in common")
    d = [other[i] - base[i] for i in ids]
    j = max(range(len(d)), key=lambda k: abs(d[k]))
    return {"n": len(ids), "mean": sum(d) / len(d), "better": sum(x > 0 for x in d), "worse": sum(x < 0 for x in d),
            "without_largest": (sum(d) - d[j]) / max(len(d) - 1, 1)}


def compare(entries: list[tuple[str, dict | None]], min_gain: float = 0.001,
            reasons: dict[str, str] | None = None) -> list[str]:
    """Rows for the baseline (first entry) and every variant; a variant given as None, or one that shares no volume
    with the baseline, gets an 'unavailable ... -> SKIP' row (never ACCEPT). The baseline itself must be present."""
    reasons = reasons or {}
    (bname, base), rows = entries[0], []
    if base is None:
        raise SystemExit(f"baseline {bname} unavailable ({reasons.get(bname, 'no summary')}); nothing to compare")
    rows.append(f"{bname}: v15 {base['mean']:.4f} (topo {base['topo']:.3f} sdice {base['sdice']:.3f} voi {base['voi']:.3f}; "
                f"n={len(base['per_case'])}) baseline")
    for name, s in entries[1:]:
        if s is None:
            rows.append(f"{name}: unavailable ({reasons.get(name, 'no summary')}) -> SKIP")
            continue
        try:
            p = paired_cases(base["per_case"], s["per_case"])
        except ValueError as error:
            rows.append(f"{name}: unavailable ({error}) -> SKIP")
            continue
        verdict = "ACCEPT" if robust_accept(p, min_gain) else "REJECT"
        rows.append(f"{name}: v15 {s['mean']:.4f} (topo {s['topo']:.3f} sdice {s['sdice']:.3f} voi {s['voi']:.3f}) "
                    f"vs {bname}: {p['mean']:+.4f}, better {p['better']}/worse {p['worse']} of {p['n']}, "
                    f"without largest {p['without_largest']:+.4f} -> {verdict}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entries", nargs="+", help="NAME=score_fixed_output.json; the first is the baseline")
    ap.add_argument("--min-gain", type=float, default=0.001)
    a = ap.parse_args()
    entries, reasons = [], {}
    for e in a.entries:
        name, path = e.split("=", 1)
        summary, reason = try_load(Path(path))
        entries.append((name, summary))
        if reason:
            reasons[name] = reason
    print("\n".join(compare(entries, a.min_gain, reasons)))


if __name__ == "__main__":
    main()
