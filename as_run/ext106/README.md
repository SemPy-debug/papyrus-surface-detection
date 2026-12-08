# External check on 106 labelled organiser volumes (report-only; white paper, Section 9.4)

The organisers published 106 labelled volumes (`sample_00807`...`sample_00916`) without scroll metadata. A participant's
probe of the hidden test set indicates that they are very likely the test volumes themselves (white paper, reference
[18]), so they were never used for training, selection or any decision. Each frozen package was replayed once on these
volumes on the VM GPU with its staged Kaggle notebook cell, after its Kaggle decision: packages 1 and 2 (`p1all-1205`,
`p1-1205`) after both were frozen and submitted on 5 December, packages 3 and 4 (`p3-1205`, `p4-1206`) after the
package-4 decision (white paper, Section 9.6). The masks were scored with the official v15 scorer against the raw labels and against
hole-filled labels (one global 3x3x3 closing, `tools/make_closed_labels.py`). `m7only-1204b` is the public M7 checkpoint
of the 1st-place team (reference, credited; its checkpoint records training on all 786 public volumes, white paper,
Section 2.3; whether it also saw these 106 volumes is not known); unlike the packages (frozen post-processing,
mirroring on), it was run with the x15 yardstick (15 majority passes) and without mirroring.

| Run | Labels | Mean over 106 volumes |
| --- | --- | --- |
| `p1all-1205` | raw    labels | v15 0.606427  topo 0.360411  sdice 0.865607  voi 0.558118 |
| `p1all-1205` | closed labels | v15 0.609741  topo 0.366622  sdice 0.865102  voi 0.562766 |
| `p1-1205` | raw    labels | v15 0.605414  topo 0.358725  sdice 0.864086  voi 0.558189 |
| `p1-1205` | closed labels | v15 0.608591  topo 0.364474  sdice 0.863579  voi 0.562846 |
| `m7only-1204b` | raw    labels | v15 0.605036  topo 0.363416  sdice 0.862279  voi 0.554896 |
| `m7only-1204b` | closed labels | v15 0.606375  topo 0.361346  sdice 0.861904  voi 0.560872 |
| `p4-1206` | raw    labels | v15 0.605214  topo 0.358520  sdice 0.863194  voi 0.558687 |
| `p4-1206` | closed labels | v15 0.607277  topo 0.360223  sdice 0.862696  voi 0.563619 |
| `p3-1205` | raw    labels | v15 0.606357  topo 0.361250  sdice 0.866261  voi 0.556544 |
| `p3-1205` | closed labels | v15 0.609399  topo 0.366851  sdice 0.865755  voi 0.560942 |

Per run: `SUMMARY.txt` (package identity, data identity, timings, means), `scores.csv` (per-volume scores, both label
versions), `scores_raw.json` / `scores_closed.json` (scorer output), `record.json`, `meta.json`, `data.json`, `stage.json`,
`preflight.json`, `plan.csv` (shapes and memory plan), `timing.tsv`, `gpu.json`, `workers_*.json`, `run.log`,
`replay.log`, `out/inference.json`, `kit/frozen_gate.txt` (the freeze gate the run passed), `laptop_handoff.json` (the
package's hand-off record) and `RESULTS.sha256` (checksums of the full result folder, verified on the VM and again on the
laptop copy: `laptop_verify.txt`; the masks, the submission archive and the score caches are not copied here).

`kit/` holds the scripts that ran the check: `ext106.sh` (laptop driver: freeze gate, seal, VM start, wait, pull,
checksum verification), `ext106_vm.sh` (VM runner: data verification, replay, scoring), `ext106_helper.py` (state, plan,
checksums, summaries), `build_m7only.py` and `stage_m7only.sh` (the M7-only reference package), `README.md` (usage), the
frozen-package list and the sandbox tests (`tests/test_ext106_kit.py`). The driver's pull step was changed on 5 December
at 17:00, after the first run had finished, from rsync to one tar downloaded and checksum-compared (decision log). The
second run (`p1-1205`) had been started by the older driver code; its rsync pull failed at 21:15 after the VM run had
completed, and the run was re-attached with the new code (`ext106.sh --pull`, 21:19). The results were unaffected.
Paths and names are redacted: `<home>` (home folder), `<project-drive>` (project folder), `<drive-mount>` (the drive's
mount point), `<marker-file>` (the file that marks the project folder), `<vm-host>` (VM address), `<host>` (laptop
machine name), `<user>` (laptop user name). In
`kit/build_m7only.py` one sentence of the reference notebook's introduction is removed.
