# Testing the deployed model

`scripts/test_model.sh` checks in one command that the deployed model reproduces its validation scores. It runs the
inference module of the Kaggle notebook on validation CTs with the final choice's models, weights, tile step,
mirroring, fusion and frozen post-processing. The masks are scored with the official Kaggle v15 metric
(0.30 × TopoScore + 0.35 × SurfaceDice (τ = 2) + 0.35 × VOI score) against both the original and the hole-filled
labels. The script then compares each volume with the expected scores in `configs/expected_scores.csv` and draws
review panels. Run `scripts/check_env.sh` first to check that the machine can run the test.

Status: `configs/final_choice.json` and the scores in `configs/expected_scores.csv` belong to the final package 1
(p1all-1205) and were added on 5 December 2026. Package 1's 192³ member (ft192all) was trained on 770 volumes, all 786 public training volumes except the 16 of scroll 44430,
including the 13 validation CTs of scroll 53997: on those CTs the test is a reproducibility check with in-sample
scores, not a validation result. The 9 CTs of scroll 44430 are out of sample (white paper, Section 9.1). On 6 December every package was tested from its archive (section "Results of every package" below).

## In short

```bash
cd <repository>
cp scripts/env.vm .env               # on the VM; on another machine: cp env.example .env and edit it (see Setup)
scripts/check_env.sh                 # read-only, about 20 s; exit status 0 = ready
scripts/test_model.sh 2770853879     # one validation CT of scroll 44430, unseen by package 1: about 3 min
scripts/test_model.sh                # all 22 validation CTs (see Runtimes)
```

The last lines of the output give the verdict (`== test_model.sh: PASS`) and the output locations: masks in
`out/masks`, the per-volume table in `out/report.md`, and the panels in `out/panels/hole-filled/index.html` and
`out/panels/raw/index.html`.

## What the test covers

- **Inference.** `python -m nnunet_comparison.kaggle_sheet_inference` is the module that the Kaggle notebook runs. It
  writes one uint8 TIFF mask per CT and `submission.zip`, then checks the archive as the notebook does: shape, dtype,
  values 0/1, and exactly one member per CT.
- **Packages.** A package archive (`vesuvius-sheet-assets.zip`) is checked before it is used:
  - its SHA-256 is compared with `handoff.json` when a stage folder is given;
  - every member is compared with the package inventory;
  - the inference runs the package's own copy of the code.
- **Hole-filled labels.** The hidden test labels were re-issued without the porous holes. The fill participants
  proposed is a binary closing with the full 3×3×3 structuring element, one iteration. The test rebuilds the hole-filled
  validation labels from the original ones with `tools/make_closed_labels.py`:
  - surface = closing(label == 1) | (label == 1);
  - ignore voxels (label 2) stay ignored.

  It then compares them voxel by voxel with the shipped set (`CLOSED_MANIFEST`).
- **Scores.** The official v15 scorer is run through `scrollsurf.evaluate`. Before scoring it checks that the
  installed metric resources match the pinned v15 manifest and that the metric sources are unchanged; the SHA-256 of
  the native Betti-matching extension is recorded with every score.
- **Comparison.** Each volume and label version is compared with `configs/expected_scores.csv`. Before the comparison,
  the test checks that the expected scores belong to the same configuration (see Inference choice).
- **Panels.** `tools/render_review.py --masks` draws the CT, label, prediction, error map and predicted sheets of each
  CT from the same mask files, together with the score breakdown and its consistency checks.

What the test does not cover:

- **The notebook's launcher** (`kaggle/launch_sheet.py`: offline wheel installation, one shard per GPU, the time
  budget). `test_model.sh` runs a single shard with no deadline, so the time guards of `kaggle_sheet_inference.py`
  (switching mirroring off, empty fallback masks) never trigger. `OUT/inference.json` records for each CT whether
  mirroring was used, and the number of empty fallback masks. `tools/final/build_from_choice.sh` replays the notebook
  offline on two CTs (see the README section Kaggle notebook).
- **Kaggle's image.** The test runs in the inference environment (Python 3.12, torch 2.15.0+cu132, nnU-Net 2.8.1),
  not in Kaggle's own image.

## Files

| File | Purpose |
|---|---|
| `scripts/check_env.sh` | read-only readiness check: environment, scorer, data, weights, inference choice |
| `scripts/test_model.sh` | the test: inference, hole-filled labels, scores, report, panels |
| `scripts/testkit.py` | the steps behind both scripts; each one can run on its own (`python scripts/testkit.py --help`) |
| `scripts/common.sh` | shared settings: reads `.env` through `tools/env.sh` and adds the settings of the kit (table below) |
| `scripts/env.vm` | `.env` for the VM layout |
| `configs/expected_scores.csv` | expected per-volume scores of the final choice and the configuration they belong to |
| `configs/final_choice.json` | the final inference choice (added after the final choice) |

## Setup

### On the VM

Everything is installed under `/root/vesuvius-work`:

| Folder | Contents |
|---|---|
| `venv` | inference environment: Python 3.12, torch 2.15.0+cu132, nnU-Net 2.8.1 |
| `metric` | official scorer: Python 3.11 with the pinned v15 resources |
| `data/val_all`, `data/val_closed` | the 22 validation CTs with their original and their hole-filled labels |
| `results-*`, `snapshots` | the model folders and checkpoint snapshots of the runs |

Copy the VM settings to the repository root: `cp scripts/env.vm .env`. Nothing else is needed.

### On another Linux machine with an NVIDIA GPU

1. Follow the README section Setup:
   - `cp env.example .env`, then set `WORK_DIR`;
   - `train/setup_env.sh` builds the inference environment;
   - `tools/setup_metric.sh` installs the official scorer in `METRIC_DIR`.
2. Data:
   - Download the competition data into `DATA_DIR`.
   - Run `python tools/prepare_data.py`. It writes `VAL_MANIFEST`, the 22 validation CTs: 13 of scroll 53997 and
     9 of scroll 44430.
   - Optional: `python tools/make_closed_labels.py` writes the hole-filled set to
     `$WORK_DIR/data/val_closed/manifest.csv`. `test_model.sh` always rebuilds these labels and compares them with this
     set when it exists.
3. Weights. The package archive is self-contained (weights, code, recipe, licences) and is the simplest to test:
   - set `TEST_CHOICE` to it in `.env`, for example
     `TEST_CHOICE=$REPO/weights/kaggle/package1/vesuvius-sheet-assets.zip`; both scripts then use it;
   - or pass it with `--choice` to `scripts/check_env.sh` and `scripts/test_model.sh`.

   Without `--choice` or `TEST_CHOICE`, both scripts use the shipped `configs/final_choice.json`, which comes before
   the archive in the default order (see test_model.sh), so an archive that is only placed in `weights/` is not used.
   To test a `final_choice.json`, place the model folders under `weights/` with the layout of `weights/SHA256SUMS`
   (`plans.json`, `dataset.json`, `fold_N/<checkpoint>`). The VM paths in the file's `"dir"` entries are relocated
   automatically: first by their last three path parts under `weights/` and `WORK_DIR`, then by the folder name under
   `weights/`.
4. Run `scripts/check_env.sh`.

Settings are read from `.env` or the environment; every key is optional:

| Key | Default | Meaning |
|---|---|---|
| `WORK_DIR` | `$HOME/vesuvius-work` | work folder (data, results; temporary files in `$WORK_DIR/tmp` unless `TMPDIR` is set) |
| `VAL_MANIFEST` | `$WORK_DIR/data/val_all/manifest.csv` | validation CTs with their original labels (columns `id,scroll_id,split,image,label`) |
| `CLOSED_MANIFEST` | `$WORK_DIR/data/val_closed/manifest.csv` | the shipped hole-filled labels; compared with the rebuilt ones |
| `METRIC_DIR` | `<repository>/work/metric` | official scorer (`venv/`, `vendor/`; score receipts in `score-cache/`) |
| `TRAIN_VENV` | `$WORK_DIR/venv` | inference environment (torch, nnU-Net, panels) |
| `WEIGHTS_DIR` | `<repository>/weights` | weights, package archives and `SHA256SUMS` |
| `TEST_CHOICE` | unset | inference choice used when `--choice` is not given |
| `TEST_THREADS` | 4 | CPU threads of the inference process |

## check_env.sh

```
scripts/check_env.sh [--choice FILE]
```

The script runs five groups of read-only checks; the only scratch files go in `$TMPDIR`:

1. **Layout:** repository, `.env`, work folder and its free space, available memory (a warning below 8 GiB), CPUs,
   GPU and its current load.
2. **Inference environment:** Python, torch with its CUDA and cuDNN builds, the visible GPUs, nnU-Net 2.8.1, and the
   trainer registration (nnU-Net must find `nnUNetTrainerSheetSSL` to load the original checkpoints). It also checks
   numpy, scipy, tifffile, connected-components-3d and matplotlib, and every installed version against
   `requirements.txt`.
3. **Official scorer in `METRIC_DIR`:** pinned v15 resources, unchanged metric sources, the native extension, a
   64³ smoke test (prediction = label must give v15 = 1.000000), and the versions against
   `requirements-metric.txt`.
4. **Validation data:** `VAL_MANIFEST` and its files, agreement with `configs/splits/split.csv` (exactly the 22
   validation CTs), and the hole-filled set.
5. **Weights and inference choice:**
   - the SHA-256 of every file listed in `$WEIGHTS_DIR/SHA256SUMS` (a mismatch fails; a missing file only warns,
     because a tester may hold only the package archive);
   - the choice that `test_model.sh` would use: its model folders and checkpoints, and whether their SHA-256 values
     are listed.

Each line starts with `[ OK ]`, `[WARN]` or `[FAIL]`. The last line counts them, for example
`check_env: 25 ok, 3 warnings, 0 failures`. The exit status is 1 if any check failed. Warnings do not block a test.
In the run on the development laptop before the final choice, the warnings were: no `.env` (the settings came from
the environment), and `weights/SHA256SUMS` not yet written (reported twice).

## test_model.sh

```
scripts/test_model.sh [options] [ID ...]      no ID: every CT of the manifest (the 22 validation CTs)
  --choice FILE   inference choice: final_choice.json (train/transition_ft.sh), a package recipe.json, a staged
                  package folder or its vesuvius-sheet-assets.zip. Default: $TEST_CHOICE, configs/final_choice.json,
                  $WORK_DIR/logs/compare192/final_choice.json, $WEIGHTS_DIR/kaggle/package1/vesuvius-sheet-assets.zip
  --manifest CSV  CTs with their original labels (default $VAL_MANIFEST)
  --images DIR    CTs without labels: predict every DIR/<id>.tif; no scores; panels show CT and prediction only
  --out DIR       output folder (default <repo>/out); an earlier test_model.sh output there is replaced
  --prob DIR      no network: post-process saved probabilities DIR/<id>.npy (sheet_predict or fuse_probs output)
  --no-mirror     mirroring off: one network pass per tile instead of eight (all axis flips); when this changes
                  the choice, the expected-score check is for information only
  --mirror        mirroring on (same rule)
  --expected CSV  expected scores (default configs/expected_scores.csv)
  --tol T         allowed |v15 - expected| per volume and label version (default 0.001)
  --workers N     scorer processes in parallel (default 1; each can need about 5 GB of memory)
  --panels WHICH  hole-filled, raw, both or none (default both)
  --no-score      masks and panels only
  --rescore       recompute scores that are already in the scorer's receipt cache
  --keep          keep the masks already in OUT (resume an interrupted run of the same configuration)
  --allow-cpu     run the network on the CPU when no GPU is visible (very slow)
```

More examples (`source tools/env.sh` first, so that `$WORK_DIR` is defined in the shell):

```bash
scripts/test_model.sh --choice weights/kaggle/package1/vesuvius-sheet-assets.zip 1642047701   # a package archive
scripts/test_model.sh --choice "$WORK_DIR/kaggle/stage-final"     # a staged package (archive checked against handoff.json)
scripts/test_model.sh --choice configs/final_choice.json --workers 4                 # 22 CTs, 4 scorer processes
scripts/test_model.sh --prob "$WORK_DIR/prob/<candidate>" 1642047701    # saved probabilities: post-processing + scores only
scripts/test_model.sh --images /data/new_scans                          # CTs without labels: masks and panels
scripts/test_model.sh --keep                                            # resume after an interruption, same arguments
```

### Inference choice

`--choice` accepts the choice file that `tools/final/build_from_choice.sh` packages, and the package forms that the
notebook reads:

- `final_choice.json`, written by `train/transition_ft.sh` (format below), or the merged choice that
  `tools/final/make_choice.py` writes from it for the build: the same fields, with the post-processing tuned on the
  hole-filled labels, plus `provenance` and `replay_ids`, which the test ignores.
- The `recipe.json` of an unpacked package; its model folders are relative to the file.
- A stage folder from `tools/stage_private_sheet.py build`, containing `handoff.json` and
  `dataset/vesuvius-sheet-assets.zip`.
- The archive `vesuvius-sheet-assets.zip` itself. It is unpacked into `OUT/assets` (about 425 MiB for one 128³ model),
  so `OUT` must be on a disk with space.

A `final_choice.json` looks like this (this is the interim test choice):

```json
{
  "validation_candidate": "interim test: VM EMA epoch 2800 (128^3), no mirroring",
  "models": [
    {"dir": "/root/vesuvius-work/results-final/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres",
     "configuration": "3d_fullres", "fold": "1", "checkpoint": "ema_ep2800.pth", "weight": 1.0}
  ],
  "mirror": false,
  "step": 0.5,
  "postprocess": {"t_high": 0.5, "t_low": 0.3, "min_size": 2000, "plane_fill": false, "plane_tile": 64,
                  "plane_max_hole": 400, "plane_min_prob": 0.0, "fill3d": false, "plug6": false,
                  "median_iter": 15, "lut_plug": true, "dust_after": 2000},
  "postprocess_grid": "fixed (m7_med15_lut_d2k)"
}
```

Field rules:

- **`checkpoint`** is a file name in `dir/fold_N` or an absolute path, for example a snapshot. An absolute path is
  staged as `build_from_choice.sh` stages it: a folder with `plans.json`, `dataset.json` and `fold_N/<checkpoint>`.
- **`postprocess`** is a `PostConfig`. When it is `null`, the frozen default
  `configs/postprocess/m7_med15_lut_d2k.json` is used, with a warning, as in `build_from_choice.sh`.
- **Several models** are combined as the weighted mean of their probabilities, or of their log-odds with
  `"fusion": "logit"`.

The plan step writes `OUT/plan.json`. Its fingerprint identifies the scored configuration:

- the checkpoint SHA-256 values;
- the folds;
- the normalised weights;
- the tile step, mirroring and fusion;
- the canonical post-processing.

For a package, the fingerprint uses the SHA-256 of each source checkpoint, which `stage_private_sheet.py` records in
the package recipe. A package therefore has the same fingerprint as the choice it was built from. This was checked:
the staged interim package passed against the expected scores of the interim choice.

`configs/expected_scores.csv` stores the fingerprint of its scores in its `# recipe:` line. The plan also prints the
score-cache key of the post-processing, for example `6d502c4c4f8ef186` for `m7_med15_lut_d2k`, which is the key that
`tune_postprocess` and `score_fixed` use for their cached results.

### Steps

| Stage | What happens |
|---|---|
| plan | resolves the choice, hashes the checkpoints, writes `OUT/assets` (recipe and model links, or the verified unpacked package) and `OUT/plan.json` |
| inputs | `OUT/input/test.csv` and `OUT/input/test_images/<id>.tif` (links), as the notebook reads them; `OUT/manifests/raw.csv` (CTs with labels) and `unlabelled.csv` |
| labels | `tools/make_closed_labels.py` → `OUT/labels-closed`; voxel-by-voxel comparison with `CLOSED_MANIFEST` |
| inference | `nnunet_comparison.kaggle_sheet_inference` → `OUT/masks/<id>.tif`, then `--archive` → `OUT/submission.zip`, `OUT/inference.json` |
| masks (`--prob`) | the recipe's post-processing on saved probabilities, with the notebook's TIFF writer, instead of the network |
| scores | the official scorer, once with the hole-filled and once with the original labels → `OUT/scores_hole-filled.json`, `OUT/scores_raw.json` |
| report | the per-volume table and the verdict → `OUT/scores.csv`, `OUT/report.md`, `OUT/summary.json` |
| panels | `tools/render_review.py --masks OUT/masks` → `OUT/panels/{hole-filled,raw,unlabelled}/index.html`; skipped with a message if `render_review.py` has no `--masks` option |

How an earlier output folder is treated:

- `test_model.sh` reuses an output folder only if it wrote that folder itself; the marker file `OUT/.test_model`
  shows this. It refuses any other non-empty folder.
- The console output is also written to `OUT/test_model.log`, and the time of each stage to `OUT/timing.tsv`.
- With `--keep`, the inference module skips the CTs whose masks exist. The fingerprint of the earlier run must be
  unchanged. Otherwise the run stops with exit status 2, and the folder keeps the plan that its masks belong to.
- The scorer keeps a receipt for each scored pair, keyed by the SHA-256 of label and mask and by the scorer settings
  (resources, native extension, parameters), in `METRIC_DIR/score-cache`. A repeated run with identical masks reads
  the receipts (`(cached)` in the log); `--rescore` recomputes them.

### Reading the report

The table has one row per CT. For each label version it shows the v15 score, the expected score, the difference and
`OK` or `DIFF` (|difference| > tolerance). It ends with the hole-filled TopoScore, SurfaceDice and VOI score.
`OUT/scores.csv` holds all terms per CT and label version: the VOI split and merge parts, the matched, predicted and
true Betti counts per dimension, and the expected score, difference and status.

| Verdict | Meaning | Exit status |
|---|---|---|
| `PASS` | every CT and label version within the tolerance | 0 |
| `FAIL: n of m comparisons outside the tolerance` | at least one `DIFF`; a line per `DIFF` shows the change of each term and the predicted Betti counts | 1 |
| `FAIL (the expected scores belong to a different configuration (differs in: ...))` | wrong weights or choice file: the fingerprints differ | 1 |
| `FAIL (the hole-filled labels differ from ...)` | the rebuilt hole-filled labels differ from the shipped set | 1 |
| `INFORMATIONAL` | `--mirror` or `--no-mirror` changed the choice; the comparison is shown but not judged | 0 |
| `NOT CHECKED` | no expected scores for any tested CT (the placeholder file, or CTs not in it); in a checked run, the CTs without expected scores are listed under the table | 0 |
| `NOT SCORED` | `--images` or `--no-score` | 0 |

Exit status 2 means a usage or setup error. Exit status 3 means that a step failed; the log `OUT/test_model.log`
names the step. A failure while drawing the panels is reported in the final lines but does not change the verdict
or the exit status.

## Expected scores and tolerance

The expected scores are the validation scores of the chosen configuration (the numbers the README reports). They come
from the validation pipeline: `sheet_predict` probabilities, post-processed and scored by `tune_postprocess` or
`score_fixed`. This pipeline is independent of the deployed module. Measured agreement with the interim model (VM EMA
checkpoint of epoch 2800, 128³, no mirroring, post-processing `m7_med15_lut_d2k`), on the development laptop:

| Comparison | CTs | Δ v15, hole-filled | Δ v15, original |
|---|---|---:|---:|
| deployed post-processing and TIFF writer on the saved validation probabilities (`--prob`) | 1642047701, 2813533679 | 0 (identical) | 0 (identical) |
| fresh inference, repository code, same GPU (two runs) | 1642047701 | +3.4e-6, +6.9e-7 | +3.6e-6, +6.9e-7 |
| fresh inference, staged package (`tools/stage_private_sheet.py`), package code (two builds) | 1642047701 | +6.9e-7, −2.7e-6 | +6.9e-7, −2.4e-6 |
| inference on the A100 (VM) vs on the RTX 5090 laptop GPU, same checkpoint and post-processing | 4 CTs | – | \|Δ\| 9.5e-7 to 2.3e-5 |

Fresh inference is close but not bit-identical, because nnU-Net's predictor switches on cuDNN autotuning
(`torch.backends.cudnn.benchmark = True`). Each process may then select different convolution algorithms. Measured on
1642047701:

- Two processes gave float16 probabilities that differ in 9.7–9.8 million of 32.8 million voxels; 1,314–1,378 voxels
  lie on the other side of 0.5 (two repetitions).
- With autotuning off and deterministic algorithms, two processes gave identical probabilities.
- Repeated calls within one process always give identical probabilities.

After post-processing, a fresh mask and the mask from the saved probabilities differed in 1,411 and 1,492 of
32.8 million voxels (two runs).

The default tolerance, 0.001 per CT and label version, is more than 40 times the largest difference measured
in these runs (2.3e-5). It is not a bound: in package 4's run of 6 December ("Results of every package" below)
the predicted component count b0 of 3978531923 fell from 96 to 94 (b1 and b2 unchanged), which moved that CT's
TopoScore by 0.0037 (hole-filled) and 0.0036 (raw) and its v15 by 0.0011 on both label versions while SurfaceDice
and VOI agreed to 1e-5; the hand-off replay of the same archive had reproduced that CT's validation mask exactly.
Reading a `DIFF`:

- Check the term breakdown printed under the table.
- A change of the predicted Betti counts (one component or tunnel more or less) moves mainly the TopoScore. Repeat
  that CT before suspecting the model.
- If all three terms shift together, the weights or the post-processing differ. Run `scripts/check_env.sh` and compare
  the checkpoint SHA-256 values with `weights/SHA256SUMS`.

## Runtimes

Measured on 4 December 2026 on the development laptop (RTX 5090 Laptop GPU 24 GB, 24 CPU threads, 31 GiB RAM), with
one 320³ CT (1642047701) and the interim 128³ model:

| Run | Stages | Total |
|---|---|---:|
| `check_env.sh` | | 16–22 s |
| `test_model.sh 1642047701`, no mirroring | plan 6 s, labels 1 s, inference 33 s (21 s for the CT), scores 97 s, panels 5 s | 142 s |
| the same from the staged package, `--panels none` | plan 5 s (archive check, unpacking, member check), inference 27 s (20 s for the CT), scores 104 s | 137 s |
| the same with `--prob` (saved probabilities) | masks 15 s, scores 103 s, panels 6 s | 133 s |
| two CTs with `--prob` (1642047701, 2813533679) | masks 27 s, scores 142 s (the first CT's scores from receipts), panels 13 s | 193 s |
| a repeated run with unchanged masks (`--prob`, 1642047701) | masks 14 s, scores 6 s (receipts), panels 7 s | 36 s |

Per CT:

| Item | Time | Memory |
|---|---:|---:|
| network and post-processing, 128³ model, no mirroring | 21 s | |
| the same with mirroring | 50 s | |
| ensemble of a 128³ and a 192³ model, no mirroring | 33 s | |
| official scorer, one label version | 46–69 s | peak 5.0 GiB |
| `check_env.sh` | | peak 1.3 GiB |

A full run of the 22 CTs on the laptop has not been measured. Estimated from the numbers above, with no mirroring and
`--workers 1`:

| Part | Estimate |
|---|---|
| inference | about 8 min |
| scores | 34–51 min (22 CTs × 2 label versions × 46–69 s) |
| panels | about 2 min |
| total | about 45–60 min |

`--workers N` divides the scoring time by up to N; each scorer process can need 5 GiB.

On the VM (A100-SXM4-80GB, 22 CPUs, 117 GiB), the final configuration takes 189 s for one CT (inference 65 s with
both models mirrored, scores 107 s for both label versions) and 25 min for the 22 CTs with `--workers 8` (1,485 s:
hole-filled labels 28 s; inference stage 868 s, of which 848 s is the 22 CTs' own inference; scores 435 s; panels
147 s).

## Example output (an interim model, then the final result)

This is fresh inference of the interim test choice above on the development laptop. The expected scores are those of
the same configuration in the validation pipeline's score caches:

```
Official v15 per volume (TopoScore / SurfaceDice / VOI on the hole-filled labels); expected: expected_interim.csv
id           scroll |   hole-filled v15  expected      delta      |           raw v15  expected      delta      |  topo sdice   voi
-----------------------------------------------------------------------------------------------------------------------------------
1642047701    53997 |          0.730147  0.730143  +0.000003   OK |          0.730019  0.730016  +0.000004   OK | 0.606 0.953 0.613
-----------------------------------------------------------------------------------------------------------------------------------
mean                |          0.730147  0.730143  +0.000003      |          0.730019  0.730016  +0.000004      | 0.606 0.953 0.613
PASS: 2 of 2 comparisons within the tolerance |delta v15| <= 0.001 per volume and label version
```

The final results, on the VM on 5 December 2026 (`scripts/test_model.sh --workers 8`, package 1 from
`configs/final_choice.json`; fresh inference, so every expected value was reproduced, not copied):

```
mean (22 CTs)        hole-filled v15 0.543248  expected 0.543248  delta +0.000000 | raw v15 0.544283  expected 0.544283  delta +0.000000
scroll 53997 (13)    in-sample for the 192³ member (ft192all was trained on these CTs)
scroll 44430 (9)     out of sample: hole-filled 0.4705, raw 0.4679
PASS: 44 of 44 comparisons within the tolerance |delta v15| <= 0.001 per volume and label version
```

The per-volume table is `out/report.md` of that run; the validation figures of the white paper (Section 9.1) are those
of the ft192 version of the same ensemble (package 2), by the rule fixed before ft192all was trained.

## Results of every package (6 December 2026)

On 6 December the test ran every package on the VM from its staged archive (`--choice <stage>/dataset/vesuvius-sheet-assets.zip`;
the archive's SHA-256 checked against the stage's `handoff.json`; the inference code is the package's own): packages 4,
2 and 3 with `run_outputs.sh`, then package 1, whose test of 5 December had read the same models through
`configs/final_choice.json`, with `run_p1_archive.sh` (as-run copies in `as_run/vm/outputs-1206/`). Each run of packages 2, 4 and 3
first compares with `configs/expected_scores.csv`, which belongs to package 1: that verdict is FAIL by design (the
report names the differing models). The binding comparison is the second one, against the package's own expected
scores, written from its validation-pipeline score caches with `scripts/testkit.py expected` and checked with
`scripts/testkit.py report --out <out> --expected <out>/expected_scores.csv`. Package 3 was trained on all 22
volumes, so no expected scores were registered for it; it was reported with
`--expected none`. Afterwards every package's masks were scored against
the sheet-wise labels (`tools/make_minfix_labels.py`):

```bash
source tools/env.sh
python -B scripts/testkit.py score --manifest <sheet-wise manifest> --masks <out>/masks --labels sheet-wise \
    --output <out>/scores_sheet-wise.json --work <scratch> --workers 8
```

| Package | Run | Archive SHA-256 | Verdict against the package's own expected scores | v15 hole-filled | v15 raw | v15 sheet-wise | Inference, 22 CTs |
|---|---|---|---|---:|---:|---:|---:|
| 1 (`p1all-1205`) | 5 Dec (`configs/final_choice.json`); 6 Dec (archive) | `43c7c986…` | PASS in both runs: 44 of 44 within 0.001 (13 volumes in-sample) | 0.543248 | 0.544283 | 0.545596 | 848 s |
| 2 (`p1-1205`) | 6 Dec | `3cc591a8…` | PASS: 44 of 44 within 0.001 | 0.530517 | 0.530808 | 0.532171 | 850 s |
| 4 (`p4-1206`) | 6 Dec | `1177d828…` | FAIL: 2 of 44 outside the tolerance (exit 1); 42 of 44 within 0.001; 3978531923 +0.0011 on both label versions (TopoScore only: predicted b0 96 to 94; see "Expected scores and tolerance") | 0.535443 | 0.536745 | 0.538087 | 746 s |
| 3 (`p3-1205`) | 6 Dec | `28194a6b…` | NOT CHECKED: trained on all 22 volumes | 0.549228 | 0.550926 | 0.553062 | 855 s |

Package 4's one difference is the case described under "Expected scores and tolerance": on 3978531923 SurfaceDice
and VOI agree to 1e-5, and the TopoScore moves by 0.0037 (0.0036 on the raw labels) because the predicted component count b0 fell from
96 to 94 (b1 and b2 unchanged). The hand-off replay
of the same archive (2 CTs, 6 December, build p4-1206) had reproduced this CT's validation mask exactly (0 of 32,768,000 voxels
differ), so the difference is run-to-run GPU non-determinism, not a different model. Package 4's mean differs from its
validation pipeline by +0.00004 (hole-filled and raw).

Package 1's run from its archive passed like its run of 5 December: 44 of 44 within 0.001 of
`configs/expected_scores.csv`, means 0.543275 (hole-filled) and 0.544309 (raw), +0.00003 and
+0.00003 against the first run. Its masks differ from those of 5 December in 30 to 688 voxels per CT
(6,825 of 656,932,864 in all). The archive's network weights equal those of the model folders tensor for
tensor (the archive leaves out the training metadata) and its inference module is byte-identical, so these are run-to-run GPU
differences. The table and the delivered outputs of package 1 are those of 5 December.

The masks, scores, reports and full review panels of every
package (package 1: the run of 5 December) are in the delivery folder (`outputs/validation/<package>/`); the per-volume metrics of all packages are in
`docs/figures/outputs/validation_per_volume.csv`.

## After the final choice (maintainers)

1. **`configs/final_choice.json`.** Copy the choice file that the final package 1 was built from (the file given to
   `tools/final/build_from_choice.sh`) to `configs/final_choice.json`. That file is the merged choice written by
   `tools/final/make_choice.py` (the choice of `train/transition_ft.sh` with the post-processing tuned on the
   hole-filled labels); it is `$WORK_DIR/logs/compare192/final_choice.json` itself only if the package was built from
   that file unmerged (`ALLOW_UNMERGED=1`).
   If the copied choice differs from the package, a test of the package archive reports
   `FAIL (the expected scores belong to a different configuration ...)`.
2. **`configs/expected_scores.csv`.** Generate it from the validation scores of that configuration, one entry per
   label version:

   ```bash
   source tools/env.sh
   python scripts/testkit.py plan --choice configs/final_choice.json --out "$WORK_DIR/tmp/plan-only"   # prints the key
   python scripts/testkit.py expected --plan "$WORK_DIR/tmp/plan-only/plan.json" \
     --entry hole-filled:<cache folder or scores JSON> --entry raw:<cache folder or scores JSON> \
     --manifest "$VAL_MANIFEST" --note "<what the scores are>" --output configs/expected_scores.csv
   ```

   A source can be a score-cache folder, where `tune_postprocess` and `score_fixed` write `<id>_<key>.json` per CT
   (the key must be the one the plan printed). It can also be a scores JSON from `scrollsurf.evaluate` or from
   `test_model.sh`. The tool writes the `# recipe:` fingerprint line and one row per CT and label version, at full
   precision.
3. **`weights/SHA256SUMS`.** Write it from `weights/SHA256SUMS.template`; `scripts/check_env.sh` verifies it.
4. **The full run on the VM.** Run `scripts/test_model.sh` there for all 22 CTs and expect `PASS`. Then fill in the
   VM runtimes above.

## Troubleshooting

| Message | Cause and remedy |
|---|---|
| `official scorer not installed at ...` | run `tools/setup_metric.sh`, or set `METRIC_DIR` in `.env`; `--no-score` skips scoring |
| `no CUDA GPU visible to ...` | use a GPU machine, `--prob DIR`, or `--allow-cpu` (slow) |
| `... is not empty and was not written by test_model.sh` | choose another `--out` |
| `--keep: the configuration changed` | run without `--keep` |
| `model folder not found; looked in: ...` | place the model folder under `weights/` (Setup), or test the package archive (`--choice` or `TEST_CHOICE`) |
| `... does not match the archive_sha256 in .../handoff.json`, `package members missing or changed` | corrupted or incomplete copy of the package; fetch it again and compare with `weights/SHA256SUMS` |
| `... still holds template placeholders ...` | the choice file is a template; use the filled-in choice |
| `FAIL (the expected scores belong to a different configuration ...)` | other weights or another choice than the expected scores; `check_env.sh` lists the checkpoint SHA-256 values |
| `FAIL (the hole-filled labels differ from ...)` | the shipped hole-filled set was made from other labels; rebuild it with `python tools/make_closed_labels.py` |
| scorer killed, out of memory | `--workers 1`, or stop other jobs; each scorer process can need 5 GiB |
| no progress after `scoring N CT(s) ...` | another scorer process uses the same `METRIC_DIR`; `scrollsurf.evaluate` serializes its callers with `METRIC_DIR/evaluate.lock` and continues when that process ends (`--workers N` gives each process its own lock) |
| `panels skipped: this tools/render_review.py has no --masks option` | an older checkout of `tools/render_review.py` |

## Credits

The test runs and scores:

- **nnU-Net v2** (MIC-DKFZ, Apache-2.0) for inference.
- **The OpenMind / SSL3D MAE ResEnc-L checkpoint** (MIC-DKFZ, CC-BY-4.0): the encoder initialisation of the tested
  own models.
- **The 2×2×2 plug lookup table** of the competition's 1st-place team (`nnunet_comparison/plug_lut.py`, Apache-2.0),
  which is part of the post-processing.
- **The M7 checkpoint** (`scrollprize/surface_m7_nnunet`, Apache-2.0), the nnU-Net component of the 1st-place
  solution, published by the Vesuvius Challenge: no submitted package contains it; only a test of the credited
  fused package, which was prepared but not submitted, would run it.
- **The competition organisers and the Vesuvius Challenge:** the data (the validation CTs and labels come from the
  Vesuvius Challenge Surface Detection competition data, which is not redistributed), the v15 metric
  (`tools/setup_metric.sh` installs it from the pinned Kaggle metric resources) and the hole-filling convention of
  the re-issued test labels.

Details, licences and citations: [NOTICE](../NOTICE).
