"""Check MANIFEST.md against the files of the repository.

    python tools/check_manifest.py              # unlisted files, listed files that are missing, changed checksums
    python tools/check_manifest.py --unlisted   # also print a manifest row (path, SHA-256) for each unlisted file
    python tools/check_manifest.py --refresh    # update the shipped SHA-256 of files without an external source and
                                                # append unlisted files; files with a source are only reported

Every manifest row reads | `path` | origin | source SHA-256 | shipped SHA-256 | change | why |, where the shipped
column is a SHA-256, "= source" (the file is a byte copy of its source) or "-" (not recorded). Exit status 1 when
anything differs. Ignored: git metadata, caches, local settings and the untracked folders of .gitignore.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROW = re.compile(r"^\| `([^`]+)` \|(.*)\|\s*$")
HEX = re.compile(r"^[0-9a-f]{64}$")
CELL = re.compile(r"(?<!\\)\|")   # cell separator; "\|" inside a cell is text
IGNORED_DIRS = {".git", "__pycache__", ".pytest_cache", ".cache", "data", "out", "work", "runs", "artifacts"}


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tracked_files() -> list[str]:
    out = []
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        ignored = set(rel.parts[:-1]) & IGNORED_DIRS
        if rel.parts[0] == "as_run":   # as-run records keep their run's out/ folder (also tracked by .gitignore)
            ignored -= {"out"}
        if not p.is_file() or ignored or p.suffix == ".pyc" or rel.parts[0] in IGNORED_DIRS:
            continue
        if rel.as_posix() in (".env", "kaggle.json") or (rel.parts[0] == "weights" and not p.name.startswith("SHA256SUMS")):
            continue
        out.append(rel.as_posix())
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unlisted", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    listed, problems, lines = {}, [], (ROOT / "MANIFEST.md").read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        m = ROW.match(line)
        if not m:
            continue
        cells = [c.strip() for c in CELL.split(m.group(2))]
        p = ROOT / m.group(1)
        if args.refresh and len(cells) >= 5 and cells[1] == "-" and m.group(1) != "MANIFEST.md" and p.is_file():
            cells[2] = f"`{sha256(p)}`"
            lines[i] = f"| `{m.group(1)}` | " + " | ".join(cells) + " |"
            line = lines[i]
            m = ROW.match(line)
        cells = [c.strip() for c in CELL.split(m.group(2))]
        if len(cells) < 5:
            problems.append(f"malformed row: {line[:80]}")
            continue
        source, shipped = cells[1].strip("`"), cells[2].strip("`")
        listed[m.group(1)] = source if shipped == "= source" else shipped
    files = tracked_files()
    for path, expected in listed.items():
        if path == "MANIFEST.md":
            continue
        p = ROOT / path
        if not p.is_file():
            problems.append(f"missing: {path}")
        elif HEX.match(expected) and sha256(p) != expected:
            problems.append(f"changed: {path}")
    unlisted = [f for f in files if f not in listed]
    problems += [f"unlisted: {f}" for f in unlisted]
    if args.refresh:
        if unlisted:
            if "## Added after the manifest was written" not in lines:
                lines += ["", "## Added after the manifest was written", "",
                          "| File | Origin | Source SHA-256 | Shipped SHA-256 | Change | Why it ships |", "|---|---|---|---|---|---|"]
            lines += [f"| `{f}` | written for this repository | - | `{sha256(ROOT / f)}` | new | |" for f in unlisted]
        (ROOT / "MANIFEST.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        problems = [x for x in problems if not x.startswith("unlisted: ")]
        print("MANIFEST.md refreshed")
    for item in problems:
        print(item)
    if args.unlisted:
        for f in unlisted:
            print(f"| `{f}` | written for this repository | - | `{sha256(ROOT / f)}` | new | |")
    print(f"{len(listed)} listed, {len(files)} files, {len(problems)} differences")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
