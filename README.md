# Papyrus surface detection with a self-trained nnU-Net

Dr. Dipl.-Ing. Seraphim Amvrazis

<p align="center">
  <img src="docs/slides/img/task_ct.png" width="320" alt="CT slice through a carbonised Herculaneum scroll">
  <img src="docs/slides/img/task_label.png" width="320" alt="The same slice with the labelled papyrus surfaces">
</p>
<p align="center"><sub>A micro-CT slice through a carbonised Herculaneum scroll (left) and its labelled papyrus surfaces
(right). Each volume is 320³ voxels; the sheets are 1.5 to 2.2 voxels thick, bend and touch. Data: Vesuvius Challenge –
Surface Detection.</sub></p>

> **At a glance.** A 3-D segmentation pipeline for papyrus surfaces in micro-CT, from raw volumes to an offline Kaggle
> submission. Package 1, own models only, scored **0.61368** on the private leaderboard (public 0.58107). That is
> equivalent to **rank 11 of 1,391**; it was a late submission, made after the competition closed, so it is not
> ranked. The post-processing contains the 1st-place team's 2×2×2 plug lookup table (Apache-2.0), credited, and the
> encoder was initialised from the OpenMind MAE checkpoint (CC-BY-4.0). The 1st-place private score is 0.62702.

## What makes this project different

The network is a standard nnU-Net, on purpose: the competition's winners showed that it works for this task. The
contribution is in measuring the problem precisely and in deciding honestly.

| | What we did | What it showed |
|---|---|---|
| 🔬 **Reverse-engineered the metric** | An exact topology counter (Betti numbers per octant) whose counts match the official scorer's, in seconds instead of minutes | Most scored topology is created by the scorer itself: blanking unlabelled voxels turns a median of **14** tunnels per volume into **115**. That explains why label-free post-processing barely moves the score |
| 🏷️ **Audited the labels** | Checked the hole-filling convention other participants proposed (3×3×3 closing) | It merges neighbouring sheets in **18 of 22** validation labels, so we rebuilt the labels sheet by sheet and scored every candidate on three label versions |
| 🧪 **Validated on unseen scrolls** | Held out two whole scrolls; kept 7 volumes sealed and opened them once, after the freeze | A **one-voxel offset** on unseen scrolls that in-sample scores hide |
| 📏 **Decisions sized by noise** | Three identical runs gave the seed noise (SE ≈ 0.0045); every rule was written down with a time before its result | A training change had to gain **+0.0089** and be better on at least 14 of 22 volumes. Most ideas failed, and the failures are reported |
| ⚡ **Efficient training** | A self-supervised pretrained encoder and the winners' recipe, on one laptop GPU and one A100 | Within **0.013** of 1st place with a fraction of the winners' compute |
| 📦 **Reproducible delivery** | An offline Kaggle notebook that checks weights, code and wheels by SHA-256, with a time guard; a one-command test kit | The test kit reproduces the validation scores within 0.001 for packages 1 and 2 |

## How it works

```mermaid
flowchart LR
    A["786 CT volumes<br/>6 scrolls"] --> B["Split by scroll<br/>4 train · 2 held out<br/>7 sealed"]
    B --> C["nnU-Net ResEnc-L<br/>encoder from OpenMind MAE"]
    C --> D["4,000 epochs at 128³<br/>+ fine-tunes at 192³ / 256³"]
    D --> E["Weight averaging<br/>EMA · snapshots · WiSE"]
    E --> F["Two-model ensemble"]
    F --> G["Post-processing<br/>hysteresis · components<br/>majority filter · plug table"]
    G --> H["Offline Kaggle notebook<br/>SHA-256 checked"]
    H --> I(["Official v15 score"])
```

Every choice in that chain went through the same loop:

```mermaid
flowchart LR
    I1["Idea"] --> R["Rule written down<br/>with a time, before the run"]
    R --> X["Run"]
    X --> S["Official scorer on<br/>22 held-out volumes"]
    S --> P{"Paired rule:<br/>gain above the noise bar,<br/>broad, both scrolls?"}
    P -- yes --> K["Kept"]
    P -- no --> N["Dropped, and reported"]
    K --> L[("Decision log")]
    N --> L
```

<p align="center"><img src="docs/figures/pipeline.png" width="900" alt="Training and inference pipeline"></p>

## Results in pictures

<p align="center"><img src="docs/slides/img/review_panel_final.jpg" width="640" alt="Label, error map of package 1 and error map of M7"></p>
<p align="center"><sub>Volume 2770853879, the median volume of scroll 44430, which package 1 never saw. Columns: label,
error map of package 1, error map of M7 (the 1st-place model, which trained on this volume). Cyan: surface found;
orange: extra surface (false positive); yellow: missed surface; purple: unlabelled, ignored by the score.</sub></p>

<p align="center"><img src="docs/figures/per_volume.png" width="560" alt="Official score per validation volume"></p>
<p align="center"><sub>The official score on every validation volume. Hollow markers are in-sample; M7 trained on all
22 volumes, so its scores here are optimistic. The gap is largest on the unseen scroll 44430.</sub></p>

<p align="center"><img src="docs/figures/training_curve.png" width="560" alt="Training curves"></p>
<p align="center"><sub>Training of the 128³ model over 4,000 epochs and of the 192³ fine-tune: loss, pseudo-Dice
and learning rate.</sub></p>

## Where this opens doors

The hard part of this task, finding thin, touching surfaces in noisy 3-D scans and getting their connectivity right,
appears in many fields. The code and the methods carry over directly:

| Field | Thin-structure problem | What transfers |
|---|---|---|
| Medical imaging | vessels, airways, cortical surfaces, retinal layers | topology-aware scoring, nnU-Net with a self-supervised encoder, label audits |
| Industrial and materials CT | battery separators and electrodes, fibre composites, cracks, porous media | thin-sheet segmentation, component repair, exact Betti-number analysis |
| Electron microscopy | cell membranes and neurites in connectomics | merges and splits measured exactly, not estimated |
| Geoscience | fault and horizon surfaces in 3-D seismic | surface extraction from noisy volumes |
| Cultural heritage | virtual unwrapping of scrolls, books and bindings | the full pipeline, from CT to surfaces |
| Any applied ML team | deciding what really works | noise-sized decision rules, sealed reserves, reproducible offline packages |

**Skills shown:** 3-D deep learning (nnU-Net, self-supervised initialisation, EMA and weight interpolation),
topology and metric analysis, experiment design and statistics, GPU training at scale (laptop, cloud A100, Colab),
offline deployment under time and memory limits, and a full write-up with a white paper and slides.

Start with the [white paper](docs/whitepaper.md) ([PDF](docs/whitepaper.pdf)) or the
[slides](docs/slides/slides.pdf). How the work was done, including the AI tools used, is described under
[How this was built](#how-this-was-built).

## Technical details

Code for the Kaggle code competition *Vesuvius Challenge – Surface Detection*: find the recto papyrus surface in
CT volumes of carbonised Herculaneum scrolls. The competition metric (v15) is
0.30 · TopoScore + 0.35 · SurfaceDice (tolerance 2 voxels) + 0.35 · VOI score.

- **Model.** A residual-encoder nnU-Net (ResEnc-L, nnU-Net 2.8.1) whose encoder starts from the OpenMind
  masked-autoencoder checkpoint. Cross-entropy plus Dice, a linear learning-rate warm-up, then poly decay;
  an exponential moving average (EMA) of the weights is kept next to the raw weights.
- **Training.** A 4000-epoch run at 128³ on 757 CTs of four scrolls. Further candidates: a 250-epoch fine-tune at
  192³ on the A100 VM and, on Colab, a 1500-epoch 128³ branch and a 250-epoch 192³ fine-tune on hole-filled labels.
  A 256³ fine-tune of the branch (ft256b) was dropped at its pre-registered cut-off (4 Dec 2026, 16:00 CET): Colab
  gave no usable A100 or G4 session in 10 attempts from 12:29 (9 were refused; the one A100 assigned, at 13:03, lost
  its connection during setup).
- **Selection.** Every candidate (checkpoint variant, mirroring, tile step, ensemble) is scored with the official
  v15 scorer on 22 CTs of two held-out scrolls and accepted only by a paired rule fixed before the results
  (`nnunet_comparison/tune_postprocess.py: robust_accept`). There are two exceptions before the freeze. The ft192all
  swap in package 1 followed its own rule, also fixed before the result: ft192all replaces ft192 unless it scores more
  than 0.005 below it on the 9 CTs of scroll 44430 (footnote under Results). The credited M7 fusion, prepared but not
  submitted, had its type and weight chosen from a development test with earlier weights and fixed before the final
  model existed (white paper, Sections 2.4 and 6.4). After the freeze, package 3 (ft786, below) has no validation
  volume left; it was not submitted, by a rule fixed before either private score was known (package 1 had to score
  more than 0.004 above package 2 on the private leaderboard and scored 0.00098 above it; white paper, Section 9.5).
  Package 4, which puts ft256 (the 192³ recipe with 256³ patches, fold 1) in place of package 2's 192³ member,
  followed a rule registered after both private scores were known (white paper, Section 9.6). It was submitted on 7
  December, before its cut-off, which had been moved once, on 6 December before submission, from 18:00 that day to
  12:00 on 7 December while Kaggle's GPU queue held its check run (`docs/claims.md`, Section 1). On the private
  leaderboard it is +0.00117 against package 2, inside the 0.004 run-to-run band, and it scored 0.00019 higher than
  package 1 (inside the band, at the same rank equivalent), which remains the pre-declared headline (Results).
- **Post-processing.** Hysteresis thresholds, removal of small components (under 2,000 voxels), a majority filter
  and the 1st-place 2×2×2 plug table, selected with the same scorer and rule.
- **Submission.** An offline Kaggle notebook (internet off) that verifies the bundled weights, code and wheels by
  SHA-256 and reproduces the validated probabilities, fusion and post-processing on the hidden CTs.

White paper: [docs/whitepaper.md](docs/whitepaper.md) (PDF: `python tools/build_paper.py --src docs/whitepaper.md
--out docs/whitepaper.pdf --author "Dr. Dipl.-Ing. Seraphim Amvrazis" --date "December 2026"`; the build runs under
WSL and prints with Chrome on Windows, `PAPER_CHROME` sets its path). Slides: [docs/slides/](docs/slides/) (PDF:
`python docs/slides/build_slides.py --values docs/slides/values.json --strict --out docs/slides/slides.pdf`, same
printer; the values file and the talk notes are described in [docs/slides/notes.md](docs/slides/notes.md)).

## Results

The final model was chosen on 5 Dec 2026 by the pre-registered rules ([docs/decision_log.md](docs/decision_log.md)).
Every package contains our own models only; M7 appears only as a reference.
The labels in parentheses are build tags: p1all-1205 is package 1, p1-1205 package 2, p4-1206 package 4 and
p3-1205 package 3.

| | Package 1 (p1all-1205, `configs/final_choice.json`) | Package 2 (p1-1205) | Package 4 (p4-1206) |
|---|---|---|---|
| Models (checkpoint, patch, weight) | 128³ snapshot average `avg5_128.pth` (fold 1), 0.5; 192³ weight interpolation `wise50.pth` of ft192all (fold 2), 0.5 | the same 128³ model, 0.5; 192³ weight interpolation `wise50.pth` of ft192 (fold 1), 0.5 | the same 128³ model, 0.5; 256³ weight interpolation `wise50.pth` of ft256 (fold 1, configuration `3d_fullres_256b1`), 0.5 |
| Inference (tile step, mirroring, fusion) | 0.5, on, probability mean | 0.5, on, probability mean | 0.5, on, probability mean |
| Post-processing | hysteresis 0.5/0.3, removal of components under 2,000 voxels, 9 majority passes, plug table, final 2,000-voxel removal (`configs/postprocess/m7_med9_lut_d2k.json`) | the same | the same |
| Validation v15, 22 CTs, hole-filled labels | 0.5432* | 0.5305 | 0.5354† |
| Validation v15, 22 CTs, raw (original) labels | 0.5443* | 0.5308 | 0.5367† |
| Validation v15, 22 CTs, sheet-wise hole-filled labels (`tools/make_minfix_labels.py`) | 0.5456* | 0.5322 | 0.5381† |
| TopoScore / SurfaceDice / VOI score (hole-filled labels) | 0.235* / 0.796* / 0.555* | 0.214 / 0.782 / 0.551 | 0.229 / 0.782 / 0.551 |
| Validation v15, the 9 CTs of scroll 44430 (out of sample for all three), hole-filled / raw labels | 0.4705 / 0.4679 | 0.4717 / 0.4687 | 0.4757 / 0.4720 |
| 7 sealed CTs of scroll 44430, v15 | 0.4592 raw / 0.4635 hole-filled | 0.4614 raw / 0.4646 hole-filled | not scored (the reserve was opened once, on 5 Dec, for packages 1 and 2) |
| 106 external organiser volumes (report-only; very likely the hidden test volumes), v15 | 0.6064 raw / 0.6097 hole-filled | 0.6054 raw / 0.6086 hole-filled | 0.6052 raw / 0.6073 hole-filled |
| Kaggle public / private leaderboard | 0.58107 / 0.61368 | 0.57989 / 0.61270 | 0.57435 / 0.61387 |
| Kaggle notebook | `seraphimamvrazis/papyrus-surface-detection-p1all2` v1 (private) | `seraphimamvrazis/papyrus-surface-detection-p1f` v1 (private) | `seraphimamvrazis/papyrus-surface-detection-p4` v1 (private) |

\* In-sample on 13 of the 22 CTs: package 1's 192³ member, ft192all, was retrained after the selection on 770 of the
786 public training volumes (all except the 16 of scroll 44430), including the 13 validation CTs of scroll 53997. By
the rule fixed before it ran, the validation figures of package 1 are those of its ft192 version, package 2 (0.5305 on
the hole-filled labels); ft192all was swapped in because on the 9 CTs of scroll 44430 the ft192all member alone stayed
within the pre-registered 0.005 tolerance of the ft192 member alone (−0.0022, 5 of 9 better); as full packages,
package 1 is 0.0011 below package 2 there (3 of 9 better). For comparison, M7 (the 1st-place solution's nnU-Net,
trained on all 786 public volumes, which include all 22 CTs, so in-sample)
scores 0.6561 on the hole-filled labels with the same post-processing.

† Package 4 (registered after both private scores) against package 2: a breakage screen, not a claim of a local gain.
Of its +0.0049 on the hole-filled labels, most comes from volume 1642047701 (+0.0979 on that volume, +0.0005 on the
other 21; white paper, Section 9.6).

Claim (wording fixed before the scores in [docs/claims.md](docs/claims.md)): Our own model, an equal-weight ensemble of two self-trained ResEnc-L nnU-Nets (128³ and 192³ patches), scored 0.61368 on the private leaderboard as a late submission. On the final leaderboard of 1,391 teams this score is equivalent to rank 11 (top 0.8%); late submissions are not ranked, and ours was made after the competition with knowledge the ranked teams did not have, including the 1st-place team's plug lookup table, which our post-processing uses (credited). The 1st-place score is 0.62702. A second variant of our own model, the same ensemble with the 192³ member trained without the 13 volumes of scroll 53997, scored 0.61270 (rank equivalent 13). Another variant of our own model, package 4 (the second variant with a 256³ fine-tune in place of its 192³ member, registered after both private scores; white paper, Section 9.6), scored 0.61387 (rank equivalent 11). It scored 0.00019 above package 1, inside the 0.004 run-to-run band; package 1 remains the pre-declared headline.
Late submissions, made after the competition closed; not ranked. The post-processing contains the 1st-place team's
2×2×2 plug lookup table (Apache-2.0), credited. The encoder was initialised from the OpenMind MAE checkpoint
(CC-BY-4.0).

"Hole-filled labels": the hidden test labels were re-issued without the porous holes; `tools/make_closed_labels.py`
fills them in our validation labels with the 3×3×3 closing participants proposed (ignore voxels kept), and
`tools/make_minfix_labels.py` closes each sheet on its own so that no two sheets merge. Candidates and post-processing are
selected on the 22 validation CTs, so the tuned validation means are optimistic; the 7 sealed CTs are scored once,
after the choice.

## Outputs, metrics and review panels

Every package's deployed inference was rerun on the 22 validation CTs with `scripts/test_model.sh` from its staged
Kaggle archive on 6 Dec. Package 1 had also run on 5 Dec, reading the same models through `configs/final_choice.json`;
its outputs below are from that run, and both runs pass ([docs/TESTING.md](docs/TESTING.md)). Package 2 passes (44 of
44 comparisons within 0.001). Package 4's verdict is FAIL: 42 of 44 comparisons are within 0.001, and on CT 3978531923
the rerun is 0.0011 higher on both label versions, all of it in TopoScore (predicted components 96 → 94), from GPU
run-to-run variation (white paper, Section 6.5). Package 3 has no expected scores, so its rerun is not compared. The
masks were scored on the original, hole-filled and sheet-wise labels:

| Folder or file | Contents |
|---|---|
| [docs/figures/outputs/](docs/figures/outputs/) | per-volume metrics of every package and label version (`validation_per_volume.csv`), the summary tables, the test-kit verdicts, the external and sealed-reserve scores, the Kaggle submissions, and the figures of the white paper's Appendix A (error maps of every package on every validation volume, packages 1, 2 and 4 on identical slices, the hosted outputs on the public test CT) |
| [docs/figures/review-final/](docs/figures/review-final/) | review panels of package 1 (5 Dec), with M7 on identical slices |
| `final-delivery/` (not published) | the masks themselves (one uint8 TIFF per CT and package) and `submission.zip`, per-volume scores, test-kit reports and full review panels of every package and volume, tagged with the in-sample status; the outputs on the 106 external volumes, the sealed reserve and the visible test CT; checkpoints and package archives; validation data with relative manifests; `SHA256SUMS` |

In-sample status: package 1 on the 13 CTs of scroll 53997 (its 192³ member was trained on them), package 3 on all 22
(training check only), M7 on all 22; packages 2 and 4 are out of sample on all 22. Commands: `scripts/test_model.sh`
(inference, scores, panels), `scripts/testkit.py score --labels sheet-wise` (sheet-wise scores),
`tools/render_review.py` (panels), `tools/error_grid_figure.py`, `tools/package_compare_figure.py`,
`tools/paired_difference_figure.py` and `tools/kaggle_output_figure.py` (figures).

## Data and validation split

The 786 public training CTs come from six scrolls. The split is by scroll, so no validation CT shares a scroll with
a training CT ([configs/splits/split.csv](configs/splits/split.csv)):

| Role | CTs | Scrolls |
|---|---|---|
| Training (fold 1) | 757 | 26002 (82), 26010 (129), 34117 (376), 35360 (170) |
| Validation | 13 | 53997 |
| Validation | 9 | 44430 |
| Sealed (one final check) | 7 | 44430 |

Out-of-sample validation CTs per model:

| Model | Trained on | Out-of-sample validation CTs |
|---|---|---|
| 128³ main run (final128, its EMA, weight averages) | fold 1: the 757 training CTs | all 22 |
| ft192: 192³ fine-tune of final128 (VM) | fold 1 | all 22 |
| Colab branch (128³), ft192c (192³, hole-filled labels) | fold 1 | all 22 |
| ft192all: the chosen 192³ fine-tune retrained on fold 2 | 770 CTs: the 757 + the 13 of scroll 53997 | only the 9 of scroll 44430 |
| ft786 (package 3, after the audit): the ft192all recipe on fold 3 (below) | all 786 public CTs: the 770 + the 16 of scroll 44430 | none; only the 106 labelled volumes published by the organisers (report-only); not submitted to Kaggle (paper, Section 9.5) |
| ft256 (package 4, registered after both private scores): the ft192 recipe with 256³ patches, fold 1 | 757 CTs (as ft192) | the 22 of scrolls 53997 and 44430 |
| M7 public checkpoint (reference only; in no submitted package) | all 786 public CTs | none |

No model of packages 1 and 2 saw a CT of scroll 44430, so the 7 sealed CTs are out-of-sample for both. They were
scored once and only then added to the training data of package 3 (ft786), which therefore has no local held-out CT. nnU-Net picks
`checkpoint_best.pth` by its pseudo-Dice on the 13 CTs of scroll 53997; for that one checkpoint those 13 CTs are not
strictly out-of-sample.

Fold 3 was built on the VM on 5 December ([docs/decision_log.md](docs/decision_log.md), 14:59): fold 2's 770 cases
plus the 16 of scroll 44430 for training, with fold 2's 13 CTs of scroll 53997, which are also in its training data, as
nnU-Net's validation fold. It is not in `configs/nnunet/splits_final.json`; its split file is
`as_run/vm/ft786/splits_final.json` (folds 0-2 equal `configs/nnunet/splits_final.json`; fold 3: 786 training / 13
validation CTs). The 106 external volumes are never used for training or for any decision. They are very likely the
hidden test volumes (a participant's probe lists 106 of these IDs among its 110 test volumes; white paper, reference
[18]), so their scores are report-only and are not independent of the Kaggle score.

## Repository layout

| Path | Contents |
|---|---|
| `nnunet_comparison/trainers/` | the sheet trainers; `nnUNetTrainerSheetSSL` trained every final model |
| `nnunet_comparison/` | inference (`sheet_predict`, `fuse_probs`, `kaggle_sheet_inference`), post-processing (`sheet_postprocess`, `plug_lut`, `topo_repair`, `topo_proxy`), scoring and selection (`score_fixed`, `tune_postprocess`, `compare_*`), checkpoint averaging, M7 staging |
| `scrollsurf/` | wrapper around the official v15 scorer (`scrollsurf.evaluate`) and manifest I/O |
| `train/` | launch, monitor and transition scripts of the runs (portable versions of the scripts that ran); `train/colab/` the Colab jobs |
| `configs/nnunet/` | SheetPlans (configurations `3d_fullres` 128³ with batch size 2, `3d_fullres_192` 192³ with batch size 2, `3d_fullres_256b1` 256³ with batch size 1), PapyrusPlans, dataset files, `splits_final.json` (folds 0, 1, 2) |
| `configs/postprocess/` | the post-processing configurations used by the decisions (see its README) |
| `configs/splits/` | the split table |
| `configs/expected_scores.csv` | expected per-volume scores of the final choice, read by the test (filled in after the final choice) |
| `tools/` | data layout, hole-filled labels, scorer setup, Kaggle staging (`stage_private_sheet.py`), packaging (`tools/final/`), review panels (`render_review.py`), white-paper figures and PDF (`paper_figures.py`, `build_paper.py`), manifest check (`check_manifest.py`) |
| `scripts/` | one-command test of the deployed model: `check_env.sh`, `test_model.sh`, `testkit.py`, VM settings `env.vm` ([docs/TESTING.md](docs/TESTING.md)) |
| `kaggle/` | the notebook's offline bootstrap (`launch_sheet.py`), wheelhouse builder and its receipt |
| `tests/` | unit tests |
| `docs/` | white paper (`whitepaper.md`) and its references (`references.md`), the timestamped pre-registered decision rules and their results (`decision_log.md`), the claim wording fixed before the Kaggle scores (`claims.md`) and the leaderboard snapshot it uses (`evidence/`), figures (`docs/figures/`), slides (`docs/slides/`), testing guide (`TESTING.md`) |
| `as_run/` | exact copies of the scripts and module versions that ran (training runs, packaging, the alignment audit of white paper Section 4.3, the package-2 candidates of 5 December in `as_run/weekend/`, Section 5.6, the sealed-reserve audit in `as_run/sealed7/` and the external check in `as_run/ext106/`, Section 9.4), with a map from each run to its files |
| `third_party/surface_m7_nnunet/` | model card of the credited M7 checkpoint (travels with any package that contains M7) |
| `weights/` | checksums of every model file (`SHA256SUMS`) and their template; the weights are not published in this repository; `SHA256SUMS` records their layout and hashes |
| `MANIFEST.md` | every file, its origin, the SHA-256 of its source and why it ships (hashes refer to the original version; see the note at its top) |

## Setup

Linux with an NVIDIA GPU for training and inference (the runs used one A100-SXM4-80GB, driver 580.178.04, and an
RTX 5090 laptop GPU); `uv`, a C++17 compiler and `make` for the scorer (CMake comes with its pinned wheels).

```bash
cp env.example .env              # set WORK_DIR, DATA_DIR, KAGGLE_OWNER; every script reads it via tools/env.sh
train/setup_env.sh               # training venv: Python 3.12, torch 2.15.0+cu132, requirements.txt, trainer shim
                                 # (train/install_shim.sh registers the trainers with nnU-Net)
tools/setup_metric.sh            # official v15 scorer in $METRIC_DIR (pinned Kaggle metric resources v15)
source tools/env.sh              # for interactive use: PYTHONPATH, nnU-Net folders, $W, $P, $MPY
```

Data (competition files from Kaggle; not redistributed here) and the pretrained encoder:

```bash
kaggle competitions download -c vesuvius-challenge-surface-detection -p "$DATA_DIR"   # then unzip in $DATA_DIR
python tools/prepare_data.py     # manifests (all 786 CTs, the 22 validation CTs, the 13 of scroll 53997, the 7 sealed CTs) + nnU-Net raw Dataset701_Papyrus + plans and splits
nnUNetv2_preprocess -d 701 -plans_name PapyrusPlans -c 3d_fullres -np 16    # one preprocessing for all patch sizes
mkdir -p "$(dirname "$SSL_CKPT")" && curl -L -o "$SSL_CKPT" \
  https://huggingface.co/MIC-DKFZ/SSL3D-checkpoints/resolve/main/ResEnc-L/DKFZ_MAE/DKFZ_MAE_ResEncL.pth
sha256sum "$SSL_CKPT"            # 2703b81cb77d07260d6d06655426d3a61b7b4405a6a74947ae2b7a9c86cb2291
```

## Training

All runs use `nnUNetTrainerSheetSSL` (`SHEET_LAMBDAS=0,0,0`: plain cross-entropy + Dice). The VM runs go through
`train/run_final.sh`, which sets the trainer's `SHEET_*` environment and logs START/END lines to
`$WORK_DIR/logs/arms.txt`; results go to `$WORK_DIR/results-<TAG>`. The Colab jobs set the same environment in
`train/colab/colab_branch.sh`.

```bash
# 1. Main run, 128^3 (fold 1): 4000 epochs, 30 warm-up epochs, LR 0.01 poly, EMA 0.99995, checkpoint every 10 epochs
train/start_main.sh                                  # CONT=--c resumes from checkpoint_latest
setsid nohup train/eval_loop.sh 100 > /dev/null 2>&1 &   # optional: snapshots + 4-CT scores every 100 epochs
setsid nohup train/watchdog.sh > /dev/null 2>&1 &        # optional: restarts the run after a crash

# 2. After the main run: ft192 (192^3, 250 epochs from final128, LR 0.005, warm-up 10, EMA 0.9998) and the
#    candidate comparisons; transition_ft.sh writes the inference choice to $WORK_DIR/logs/compare192/final_choice.json
setsid nohup train/transition_vm.sh > /dev/null 2>&1 &
setsid nohup train/transition_ft.sh > /dev/null 2>&1 &
#    (ft192 alone: FT_INIT=$WORK_DIR/snapshots/final128.pth train/start_ft.sh)

# 3. ft192all: the same fine-tune on fold 2 (770 CTs), then a prediction of the 9 scroll-44430 CTs
setsid nohup train/ft192all/start_ft192all.sh > /dev/null 2>&1 &     # waits for transition_ft.sh's choice
#    (directly: TAG=ft192all EPOCHS=250 INIT_CKPT=$WORK_DIR/snapshots/final128.pth LR=0.005 WARMUP=10 COMPILE=t \
#     SAVE_EVERY=5 DA=16 SHEET_EMA=0.9998 train/ft192all/run_all.sh nnUNetTrainerSheetSSL 0,0,0 0 3d_fullres_192)
```

On the A100 the main run took about 32 s per epoch (epoch 580 on 3 Dec 10:42 UTC to epoch 3431 on 4 Dec 12:06 UTC).
The main run as it actually ran (first 230 epochs on a laptop under shorter schedules, EMA from epoch 530, restarts)
is documented in [as_run/README.md](as_run/README.md); a single `train/start_main.sh` launch reproduces its final
schedule, not that history.

**Colab jobs** (`train/colab/jobs/*.env`: branch, ft192c; ft256b is defined but did not run). On a Colab GPU
session with the repository in `/content/code`, the preprocessed Dataset701 in `/content/nn/preprocessed` (with
`configs/nnunet/splits_final.json`), the initial weights in `/content/snap/` and the 22-CT manifest as
`/content/val_manifest.csv`:

```bash
pip install nnunetv2==2.8.1 dynamic-network-architectures==0.4.4 batchgenerators==0.25.6 batchgeneratorsv2==0.3.8 \
  acvl-utils==0.2.7 connected-components-3d==4.1.1 tifffile SimpleITK blosc2 einops   # on the image's torch
bash /content/code/train/install_shim.sh python
cp /content/code/train/colab/{colab_branch.sh,job_queue.sh,pre_closed_labels.sh} /content/
cp /content/code/train/colab/jobs/ft192c.env /content/job.env && bash /content/job_queue.sh
```

ft192c trains on hole-filled labels: `python tools/close_preprocessed_seg.py
$nnUNet_preprocessed/Dataset701_Papyrus/PapyrusPlans_3d_fullres OUT 8`, then
`cd OUT && tar -cf ../closedseg701.tar *_seg.b2nd && cd .. && md5sum closedseg701.tar > closedseg701.tar.md5`, then copy both
files to the rclone folder named by `CLOSED_LABELS_REMOTE`; the job's pre-step `pre_closed_labels.sh` installs them.

## Inference

```bash
M=$WORK_DIR/results-final/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres
python -m nnunet_comparison.sheet_predict --model $M --fold 1 --checkpoint checkpoint_final_ema.pth \
  --manifest $VAL_MANIFEST --split val --out $WORK_DIR/prob/ema128 [--mirror] [--step 0.5]   # float16 probabilities
python -m nnunet_comparison.fuse_probs --out $WORK_DIR/prob/ens $WORK_DIR/prob/a:0.5 $WORK_DIR/prob/b:0.5 [--mode logit]
python -m nnunet_comparison.average_checkpoints --out $M/fold_1/avg.pth A.pth B.pth C.pth   # weight average
```

Masks for hidden CTs come from `nnunet_comparison/kaggle_sheet_inference.py` (probabilities as in `sheet_predict`,
fusion, frozen `PostConfig` from `nnunet_comparison/sheet_postprocess.py`, TIFF masks, `submission.zip`); the Kaggle
notebook runs it.

## Evaluation

All scores use the official Kaggle v15 scorer (`$MPY`, installed by `tools/setup_metric.sh`).

```bash
# one frozen post-processing configuration on cached probabilities (per-volume results cached in --out)
$MPY -m nnunet_comparison.score_fixed --prob $WORK_DIR/prob/ema128 --manifest $VAL_MANIFEST \
  --config configs/postprocess/m7_med15_lut_d2k.json --out $WORK_DIR/post/ema128_m15 --workers 4
# post-processing selection (grid v5; v6 adds the closing steps) with the robust paired rule
$MPY -m nnunet_comparison.tune_postprocess --prob $WORK_DIR/prob/ema128 --manifest $VAL_MANIFEST \
  --out $WORK_DIR/post/ema128_v5 --grid v5 --workers 4
# paired comparisons
$MPY -m nnunet_comparison.compare_variants base=base.json cand=cand.json    # score_fixed summaries
$MPY -m nnunet_comparison.compare_dirs BASE_OUT CAND_OUT                    # score_fixed output folders
# TIFF masks on disk
$MPY -m scrollsurf.evaluate --manifest $VAL_MANIFEST --predictions MASK_DIR --output scores.json --split val
# hole-filled validation labels (the primary labels for the final post-processing, like the hidden test labels;
# the original labels are reported next to them): writes $WORK_DIR/data/val_closed/manifest.csv
python tools/make_closed_labels.py
# review panels (CT, label, prediction, error map, predicted sheets) with the official scores of the drawn masks;
# --masks MASK_DIR draws deployed TIFF masks instead, as scripts/test_model.sh does
python tools/render_review.py --manifest $VAL_MANIFEST --prob $WORK_DIR/prob/ema128 \
  --config configs/postprocess/m7_med15_lut_d2k.json --scores-labels raw \
  --scores $WORK_DIR/post/ema128_m15:configs/postprocess/m7_med15_lut_d2k.json --out $WORK_DIR/review/ema128
# white-paper figures: training curve and snapshot scores from the training logs and the monitor lines; the M7
# reference line needs --m7 '<scoring dir>:<config>', and ft192's curves after epoch 4,000 need --ft-logs
python tools/paper_figures.py --events $WORK_DIR/logs/arms.txt --out docs/figures \
  --logs $WORK_DIR/results-final/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres/fold_1 \
  --ft-logs $WORK_DIR/results-ft192/Dataset701_Papyrus/nnUNetTrainerSheetSSL__SheetPlans__3d_fullres_192/fold_1 \
  --m7 "<M7 scoring dir>:configs/postprocess/m7_med15_lut_d2k.json"
# training curves, monitor scores and scored variants from the logs: tables, figures, summary
python tools/final_report.py --work $WORK_DIR --out reports/final
```

## Kaggle notebook

The submission is a private Kaggle dataset (weights, code, wheels, recipe, licences in one SHA-256-checked archive)
plus a notebook that runs offline on Kaggle's two T4 GPUs, one shard per GPU, and switches mirroring off if the time
budget requires it.

The commands below run as written from the repository root, in a shell that has sourced `tools/env.sh` with a `.env`
(Setup), on the machine that holds the choice's model folders: `train/transition_ft.sh` records the absolute paths of
the machine that trained, and the build fails before staging if a `plans.json`, `dataset.json` or checkpoint named by
the choice is missing (to build elsewhere, copy the results folders to the same paths). They also need the
candidate's stored validation probabilities (`$WORK_DIR/prob/$CAND`; a copy may be named `vm_$CAND`), at least for
both replay CTs; the hole-filled labels (`tools/make_closed_labels.py`); the replay CTs' images in
`$DATA_DIR/train_images`; `KAGGLE_OWNER` and `SHEET_WHEELHOUSE` in `.env`; and a CUDA GPU. The replay CTs must be
validation CTs (listed in `$VAL_MANIFEST`, role `val_*` in `configs/splits/split.csv`); `package_kaggle.sh` also
refuses a sealed CT when it runs on its own. The replay step of packages 1 and 2 (5 December, run on the VM's
A100) took 1.5 and 2.9 minutes and peaked at about 6.2 GiB of host memory (resident set); a build that replays on a laptop
needs that much free RAM, so run it when no other GPU or scoring job is running.

```bash
# offline wheels for the Kaggle GPU image (needs CPython 3.13 on Linux x86_64); receipt of the shipped build:
# kaggle/wheelhouse/nnunet-wheelhouse.json; --lock pins the versions of that build
python3.13 kaggle/prepare_v174_projected_wheelhouse.py --work "$WORK_DIR/wheel-build" --out "$SHEET_WHEELHOUSE" \
  --lock kaggle/wheelhouse/constraints.txt
# the frozen choice of train/transition_ft.sh and its validation candidate (the folder of its stored probabilities)
CHOICE=$WORK_DIR/logs/compare192/final_choice.json
CAND=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["validation_candidate"])' "$CHOICE")
# post-processing of the candidate, tuned against the hole-filled labels (grid v6)
$MPY -m nnunet_comparison.tune_postprocess --prob "$WORK_DIR/prob/$CAND" \
  --manifest "$WORK_DIR/data/val_closed/manifest.csv" --out "$WORK_DIR/post/${CAND}_closed_v6" --grid v6 --workers 4
# merge it into the choice (OUT must not exist): checks the configuration strictly and that the stored probabilities
# of both replay CTs exist; records "provenance" and "replay_ids" (default 3978531923 2544642863). The ft192all
# variant adds --swap-192-dir DIR --candidate NAME --replay-ids 2770853879 2544642863; --plane-fill-off is the
# plane-fill amendment; an already merged choice is refused as input unless --remerge (the provenance keeps the chain)
# package 4 (p4-1206) was merged with the as-run copy as_run/laptop/ft256/make_p1_choice.py P2_CHOICE - OUT
# --postprocess-from P2_CHOICE --swap-192-dir DIR --swap-192-fold 1 --swap-192-config 3d_fullres_256b1 --candidate NAME
# (P2_CHOICE: package 2's merged choice; as run in as_run/laptop/ft256/b_p4.sh; as_run/README.md, section ft256): this
# make_choice.py keeps the swapped member's 3d_fullres_192 configuration and cannot build package 4
$MPY tools/final/make_choice.py "$CHOICE" "$WORK_DIR/post/${CAND}_closed_v6" "$WORK_DIR/kaggle/choice-final.json"
# package the merged choice, bind it to $KAGGLE_OWNER, replay the notebook offline on its two replay CTs, score them and
# check the replayed masks against the post-processed validation probabilities (tools/replay_match.py); fails on a
# mismatch, on a choice without provenance (ALLOW_UNMERGED=1 overrides) and without the stored probabilities
# (ALLOW_NO_MATCH=1 overrides), and before staging on a merged choice without post-processing, an empty model list or
# a missing model folder; prints the shipped post-processing and saves it (shipped_postprocess.txt)
tools/final/build_from_choice.sh "$WORK_DIR/kaggle/choice-final.json" final
# a package with the credited M7 checkpoint (the fusion of the 4 Dec dry run; never submitted) adds:
#   CREDIT="..." NOTICE=third_party/surface_m7_nnunet/README.md SUFFIX=m7
tools/final/publish_kaggle.sh "$WORK_DIR/kaggle/stage-final" final   # private upload; submit from Kaggle
```

Provenance paths: `make_choice.py` writes an input inside `$WORK_DIR` as `$WORK_DIR/...`. A path outside it (for
example a copy of the choice in a temporary folder) stays absolute in the provenance, and the tool prints a NOTE for
each one. Merge from files under `$WORK_DIR`, or redact those paths before the merged choice ships (for example as
`configs/final_choice.json`, see [docs/TESTING.md](docs/TESTING.md)).

## Testing

One command checks that the deployed model reproduces its validation scores: inference with the Kaggle notebook's
module, TIFF masks, the official v15 scorer on the original and the hole-filled labels, a per-volume comparison with
`configs/expected_scores.csv` and review panels from the same masks.

```bash
cp scripts/env.vm .env           # on the training VM; elsewhere: cp env.example .env and edit it
scripts/check_env.sh             # read-only readiness check; exit status 0 = ready
scripts/test_model.sh 2770853879 # one validation CT (scroll 44430, unseen by package 1); no ID: all 22
```

Details, options, verdicts, tolerance and runtimes: [docs/TESTING.md](docs/TESTING.md).

## How this was built

I set the goal and the limits of the project, approved the plan and every Kaggle submission, made the delivery
decisions and reviewed the results. The hands-on work was done with AI coding agents under my direction:

| Tool | Period | Tasks |
|---|---|---|
| OpenAI Codex | 25–27 Nov 2026, a small rehearsal | data pipeline, small models, the official scorer set-up, an offline Kaggle notebook |
| Claude Code (Anthropic) | 2–7 Dec 2026, the main project | code and debugging, literature and Kaggle-discussion search, architecture options, running and monitoring the training, the white paper, slides and README |
| ChatGPT | December 2026 | a list of ideas, which I passed to the agents and which were tested or ruled out (white paper, Section 5.5) |

Within the limits I set, the agents made many technical choices under standing approvals; the timestamped decision
rules and their results are in [docs/decision_log.md](docs/decision_log.md). Errors found along the way, such as reading the
first-call GPU memory peak instead of the steady state, are reported in the white paper.

## Not included in this public version

The competition data, the trained weights, the masks and package archives, and the private Kaggle notebooks and
datasets are not published here. Work-folder paths in the run records were renamed to `vesuvius-work`.

## Credits

- nnU-Net v2 and its libraries (MIC-DKFZ, Apache-2.0).
- OpenMind / SSL3D MAE ResEnc-L checkpoint (MIC-DKFZ, CC-BY-4.0): the encoder initialisation of every own model.
- The 1st-place team of the competition (Tony Li, OzanM., Yiheng Wang, PaulG.): the 2×2×2 plug lookup table
  (`nnunet_comparison/plug_lut.py`, Apache-2.0), used in the fixed configurations of the candidate comparisons and
  in the frozen post-processing of every package, and the M7 checkpoint `scrollprize/surface_m7_nnunet`
  (Apache-2.0), used as the reference model, for post-processing screening and in a credited fused package that was
  prepared but not submitted; never part of any submitted package.
- The 2nd-place team (M. Heuser and D. Nguyen): M. Heuser's global and local sheet-interpolation notebooks
  (Apache-2.0), tested in the post-processing screens and part of no package.
- The competition organisers and the Vesuvius Challenge for the data, the metric (the v15 scorer, MIT, with
  Betti-Matching-3D, MIT) and the hole-filling convention of the re-issued test labels.

Details, licences and citations: [NOTICE](NOTICE).

## License

The code in this repository is licensed under the Apache License 2.0 ([LICENSE](LICENSE)). Third-party components
keep their own licences ([NOTICE](NOTICE)). The competition data are not included.
