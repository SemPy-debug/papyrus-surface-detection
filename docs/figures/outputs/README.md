# Outputs and metrics of every package

The figures of the white paper's Appendix A and the collected metrics of every package's deployed outputs. The masks
themselves, the full per-volume score files, the test-kit reports and the full review panels are in the delivery
folder (`outputs/validation/`), on the author's drive and on the VM.

| File | Contents |
|---|---|
| `validation_per_volume.csv` | official v15 and its terms (TopoScore, SurfaceDice, VOI score, VOI split and merge, Betti counts predicted / true / matched) per package, validation volume and label version (raw, hole-filled, sheet-wise), with the volume's in-sample status for that package |
| `validation_summary.csv`, `validation_summary.md` | means per package and label version over all 22 volumes, per scroll and over the volumes the package never trained on |
| `per_volume_hole-filled.md`, `per_volume_raw.md`, `per_volume_sheet-wise.md` | v15 per volume, one column per package (Appendix A.2) |
| `testkit_verdicts.csv` | each package's test-kit run: comparison with its own expected scores, means, inference time, mirroring and empty-mask fallbacks |
| `ext106_per_volume.csv`, `ext106_summary.csv` | the 106 external organiser volumes (report-only; very likely the hidden test volumes) |
| `sealed_reserve_per_volume.csv`, `sealed_reserve_summary.csv` | the one-time audit on the 7 sealed volumes of scroll 44430 (5 December) |
| `kaggle_submissions.csv` | the late submissions: submission reference, notebook version, date, public and private score, rank equivalent |
| `grid_p1_hole-filled.png`, `grid_p2_hole-filled.png`, `grid_p4_hole-filled.png`, `grid_p3_hole-filled.png` | error maps of each package on all 22 validation volumes, centre axial slice of the scored region, hole-filled labels (`tools/error_grid_figure.py`) |
| `packages_compare.png` | packages 1, 2 and 4 on identical slices of two volumes (`tools/package_compare_figure.py`) |
| `kaggle_visible_test.png` | the hosted Kaggle outputs on the competition's public test volume, which has no label (`tools/kaggle_output_figure.py`) |

In-sample status: package 1 on the 13 volumes of scroll 53997 (its 192³ member was trained on them), package 3 on all
22 (training check only); packages 2 and 4 are out of sample on all 22. "Hole-filled" and "sheet-wise" are our
reconstructions of the organisers' hole-free test labels (`tools/make_closed_labels.py`, `tools/make_minfix_labels.py`).
The review panels draw only the raw and hole-filled labels; sheet-wise results are numbers only.
