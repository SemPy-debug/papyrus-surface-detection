# Sealed-reserve audit (5 December 2026; white paper, Section 9.4)

The 7 volumes of scroll 44430 that no model of ours had seen and no decision had used, opened once after both packages
were frozen and submitted. One run scored package 1 (`p1all-1205`), package 2 (`p1-1205`) and the reference
`m7only-1204b` (the public M7 checkpoint, trained by the 1st-place team on these volumes: in-sample, reference only).
Each package's staged notebook cell was replayed on the laptop GPU and its masks were scored with the official v15
scorer against the raw labels and against hole-filled labels (one 3x3x3 closing, `tools/make_closed_labels.py`).
Afterwards the 7 volumes joined the training data of package 3 (white paper, Section 9.5).

Per package: `results.md` (per-volume table), `results.csv` / `results.json` / `scores_*.json` (scores),
`provenance.json` and `inputs_sha256.txt` (package and input checksums), `inference.json` and `timing.json`
(replay details), `summary.txt`. `reserve_status.json` and `summary.tsv` cover the run. Paths are redacted
(`<home>`, `<project-drive>`) and so are the host and user names; the masks are not included.
