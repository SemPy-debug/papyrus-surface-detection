# As-run record

The portable code in `train/`, `tools/` and `nnunet_comparison/` is the newest version of every file. This folder
keeps exact copies of the scripts and module versions that actually produced the runs, and maps each run to them.
The copies are records, not entry points: they use the original machines' paths and layouts.

Redactions (and nothing else): the VM address is written `<vm-host>`, the project drive `<project-drive>`, the home
folder `<home>`, the laptop's work folder `<laptop-work>`, an SSH key path `<ssh-key>`, a session's temporary folder `<tmp>`, the drive's mount point
`<drive-mount>`, the file that marks the project folder `<marker-file>`, and the laptop's machine and user names `<host>`
and `<user>`; four comment lines of `laptop/p1_early.sh` and `laptop/p1_resume.sh` that named who ran steps by hand are
reworded in neutral words; in `vm_code/tools/stage_private_sheet.py` one sentence of the notebook introduction and of the dataset
description is removed, and in `ext106/kit/build_m7only.py` one sentence of the reference notebook's introduction. [MANIFEST.md](../MANIFEST.md) gives the SHA-256 of every
original file.

## Machines

| Machine | Hardware | Work folder | Environment |
|---|---|---|---|
| laptop | RTX 5090 Laptop GPU, WSL2 | `~/vesuvius-work` | `laptop/env.sh` |
| VM | A100-SXM4-80GB, Ubuntu 26.04.1, driver 580.178.04, 22 CPU cores | `/root/vesuvius-work`, code in `code/` | `vm/env.sh`, `vm/vm_setup_env.sh`, `vm/vm_requirements.txt` |
| Colab | A100 sessions (a new session falls back to G4 when no A100 is available) | `/content` | `colab/setup_env.py`, `colab/setup_code.py`, code from `code.tgz` of 3 Dec 14:12 CET |

The 21 files at the top level of `vm/` and the 3 in `vm/ft192all/` were copied from the VM on 4 Dec. 22 of these 24
files (all but `vm_requirements.txt` and `vm_setup_env.sh`, copied read-only) were compared by MD5 with the laptop mirror
`~/vesuvius-work/vm` that day; each of the 24 is a byte copy of the VM file except the redacted `vm/env.sh`. `vm/ft786/`
was copied on 5 Dec, `vm/ft256/` and `vm/outputs-1206/` on 6 Dec; they are byte copies except `vm/ft786/prep786.py`,
`vm/ft786/val9.csv` and `vm/ft786/val9_inputs.sha256` (`<home>` redacted). Times below are marked UTC or CET, as in the logs.

## Trainer versions

| Version | File | MD5 | Used by |
|---|---|---|---|
| current | `nnunet_comparison/trainers/nnUNetTrainerSheet.py` | `e2385b616d80210474c33240e4088a3c` | ft192, ft192all, ft786, ft256, every Colab job (branch, ft192c; ft256b did not run) |
| before the rollback guard | `trainer/nnUNetTrainerSheet.pre_rollback.py` | `2f943e1eed200d969ef4d5c6a181292c` | main run, epochs 580-4000 |
| earlier revisions | not kept | - | main run, epochs 0-580 |

Run status (final): the main run completed all 4,000 epochs on 4 Dec (training done 17:10 UTC); ft192 completed on the VM on 5 Dec 01:12 CET and ft192all on 5 Dec 08:53 CET; ft192c completed on Colab on 5 Dec 06:00 CET and was rejected by its rule; ft786 completed on the VM on 5 Dec 23:04 CET and ft256 on 6 Dec 06:20 CET; ft256b did not run. When this record was
written (4 Dec 2026, 14:30 CET) the main run was still training, ft192 and ft192all had not started, the Colab branch
had finished, ft256b was retrying after Colab capacity errors, and ft192c was waiting for final128. ft256b was then
dropped at its pre-registered cut-off (4 Dec 16:00 CET, `colab/ft256b_cutoff.sh`): Colab gave no usable A100 or G4 GPU
session in 10 attempts from 12:29 to 15:59 (9 were refused; the one A100 assigned, at 13:03, lost its connection
during setup).

The pre-rollback file is reconstructed: the current trainer with the `SHEET_ROLLBACK` edit of 3 Dec 10:51 UTC
reversed (three replacements). Its MD5 equals the one recorded when it was deployed on 3 Dec 10:37 UTC; the
running main-run process loaded it at its restart at 10:41 UTC, and the guard (deployed 10:53 UTC) never reached that
process. The trainer edits of 3 Dec recorded in the development log are: 09:59 EMA added; 10:06 exact running mean
before the EMA horizon; 10:12 a change to the full-checkpoint loader for the geometry-head trainers (the main
run never loads a full checkpoint: it starts from the pretrained encoder); 10:24 the EMA averages each shared tensor once; 10:31 robust saving and restoring of the EMA
files; 10:51 the rollback guard. Epochs 0-530 ran revisions from before the EMA was added, epochs 530-580 the EMA
revision that was current at the 10:13 restart; neither was kept as a separate file.

## 128³ main run (`TAG=final`, `results-final`, fold 1: 757 / 13, `3d_fullres`)

| Segment | Start | Machine | Epochs | Launch | Schedule (`SHEET_EPOCHS`) | EMA |
|---|---|---|---|---|---|---|
| 1 | 2 Dec 17:03 CET | laptop | 0-10 | the laptop's `run_final.sh` (byte-identical to `vm/run_final.sh.bak_1203`) | 1600 | off |
| 2 | 2 Dec 17:22 CET | laptop | 10-235 | the same with `CONT=--c` | 1800 | off |
| 3 | 3 Dec 07:28 UTC | VM | 230-530 | `vm/start_resume.sh` (before its `SHEET_EMA` line) | 4000 | off |
| 4 | 3 Dec 10:13 UTC | VM | 530-580 | `vm/restart_ema.sh` -> `vm/start_resume.sh` | 4000 | 0.99995, started from the loaded weights |
| 5 | 3 Dec 10:41 UTC | VM | 580-4000 | `vm/restart_trainer.sh` -> `vm/start_resume.sh` | 4000 | 0.99995, restored from `checkpoint_latest_ema.pth` |

The START lines in `logs/arms.txt` (both machines) read:

```
2026-12-02T17:03:22+01:00 START final nnUNetTrainerSheetSSL 3d_fullres lambdas=0,0,0 warmup=0 epochs=1600 init=ssl lr=default warmup=30 compile=t
2026-12-02T17:22:40+01:00 START final nnUNetTrainerSheetSSL 3d_fullres lambdas=0,0,0 warmup=0 epochs=1800 init=ssl lr=default warmup=30 compile=t --c
2026-12-03T07:28:23+00:00 START final nnUNetTrainerSheetSSL 3d_fullres lambdas=0,0,0 warmup=0 epochs=4000 init=ssl lr=default warmup=30 compile=t --c
2026-12-03T10:13:35+00:00 START final nnUNetTrainerSheetSSL 3d_fullres lambdas=0,0,0 warmup=0 epochs=4000 init=ssl lr=default warmup=30 compile=t --c
2026-12-03T10:41:35+00:00 START final nnUNetTrainerSheetSSL 3d_fullres lambdas=0,0,0 warmup=0 epochs=4000 init=ssl lr=default warmup=30 compile=t --c
```

("warmup=0" is the skeleton-loss warm-up, "warmup=30" the learning-rate warm-up.) The VM continued from the laptop's
epoch-230 checkpoint; the larger epoch budget raised the poly learning rate from 0.00895 (end of segment 2) to
0.00955 (start of segment 3). The bash parent of segments 3-5 runs `vm/run_final.sh.bak_1203`, the launcher before
the 3 Dec fix that logs the trainer's real exit status (`vm/deploy_fixes.sh`); the laptop launcher is byte-identical
to it. The VM segments used 16 augmentation workers (`DA=16`). Around the run: `vm/eval_loop.sh 100` (since
3 Dec 10:11 UTC, snapshots every 100 epochs and the EVAL/EVAL2/EVAL3/EVALEMA lines), `vm/watchdog.sh` (re-armed by
`vm/deploy_fixes.sh` on 3 Dec 14:58 UTC) and `vm/transition_vm.sh` (armed on 3 Dec 14:58 UTC by
`vm/rearm_transitions.sh`). Portable equivalent: `train/start_main.sh`.

## ft192 (`TAG=ft192`, `results-ft192`, fold 1, `3d_fullres_192`)

Started by `vm/transition_vm.sh` when the main run has written `checkpoint_final.pth`: `vm/start_ft.sh` ->
`vm/run_final.sh` (both as installed by `vm/deploy_fixes.sh`), 250 epochs from `snapshots/final128.pth`, LR 0.005,
warm-up 10, EMA 0.9998, checkpoint every 5 epochs, 16 workers; current trainer. Monitor `vm/eval_loop2.sh` (every 25
epochs), guard `vm/watchdog2.sh`. The candidates and the inference choice (`logs/compare192/final_choice.json`) come
from `vm/transition_ft.sh` (armed on 3 Dec 14:58 UTC), with the VM module versions in `vm_code/`; post-processing
grid from `logs/tune_grid.txt` (`v5`). `vm/start_ft.sh.bak_1203` and `vm/transition_ft.sh.bak_1203` are the versions
replaced by `vm/deploy_fixes.sh` (no fine-tune guard; no rollback to the 128³ choice). Portable equivalents:
`train/transition_vm.sh`, `train/start_ft.sh`, `train/transition_ft.sh`.

## ft192all (`TAG=ft192all`, `results-ft192all`, fold 2: 770 / 13, `3d_fullres_192`)

`vm/ft192all/start_ft192all.sh` (armed on 4 Dec 09:04 UTC, start deadline 5 Dec 06:30 UTC) waits for the choice of
`vm/transition_ft.sh`, adds fold 2 with `vm/ft192all/split_fold2.py` and trains with `vm/ft192all/run_all.sh` the
recipe of ft192 on all 770 VM cases (the 757 training CTs and the 13 of scroll 53997); current trainer. It then
predicts the 9 CTs of scroll 44430 with the chosen checkpoint variant, tile step and mirroring. Out-of-sample only on
those 9 CTs. Portable equivalent: `train/ft192all/`.

## ft786 (package 3, after the audit; `TAG=ft786`, `results-ft786`, fold 3: 786 / 13, `3d_fullres_192`)

Registered on 5 Dec at 14:43 CET, after both packages had been submitted (decision log). `laptop/ft786/launch_after_audit.sh`
waited for the sealed audit to finish (14:57:31 CET), uploaded the 7 reserve volumes to the VM with SHA-256 checks on both
ends, preprocessed them with `vm/ft786/prep786.py add` (input list `vm/ft786/sealed7.csv`), appended fold 3 with
`prep786.py split` and started `vm/ft786/start_ft786.sh` (13:59:01 UTC). Its first attempt (14:57:37 CET) stopped after one
upload because ssh inside the read loop consumed the volume list; the shipped copy is the fixed version, rerun at
14:57:58. Earlier the same day `prep786.py verify` had re-preprocessed the stored case 1108059824 with nnU-Net's
preprocessor and the stored plans (arrays and properties identical) and `prep786.py add` had added the 9 validation
volumes of scroll 44430 (`vm/ft786/val9.csv`; raw files as listed in `vm/ft786/val9_inputs.sha256`).
`vm/ft786/splits_final.json` is the split file ft786 trained with: folds 0-2 equal `configs/nnunet/splits_final.json`;
fold 3 trains on fold 2's 770 cases plus the 16 volumes of scroll 44430 (786) and validates on fold 2's 13 CTs of scroll
53997, which are in its training data, so nnU-Net's end-of-training check is in-sample. `start_ft786.sh` trains with
`vm/ft786/run_786.sh` the ft192all recipe unchanged (initial weights `final128.pth`, 250 epochs, LR 0.005, warm-up 10,
EMA 0.9998, checkpoint every 5 epochs, compile, 16 workers; current trainer), resumes a crashed run from its last
checkpoint, and writes `wise50.pth`, the mean of `final128.pth` and `checkpoint_final.pth`. No public volume is out of
sample for ft786. Training ended on 5 Dec at 23:04 CET; `laptop/ft786/b_ft786.sh` then predicted the 9 CTs of
scroll 44430 with ft786 (in-sample, for the replay check only), merged package 1's choice with ft786 in the 192³ slot and
built package 3 (`p3-1205`, SUFFIX p3): REPLAY MATCH, post-processing key equal to package 1's. It was not published or
submitted: the 14:43 rule required package 1 to beat package 2 by more than 0.004 on the private leaderboard.

## ft256 (package 4, after both private scores; `TAG=ft256`, `results-ft256`, fold 1: 757 / 13, `3d_fullres_256b1`)

Registered on 5 Dec at 20:53 CET, after both private scores were known and before the model existed (decision log; white
paper, Section 9.6). `vm/ft256/start_ft256.sh` waited for ft786's END line (23:04 CET) and trained ft192's recipe through
`vm/run_final.sh` with the 256³ configuration at batch size 1: initial weights `final128.pth`, 250 epochs, LR 0.005,
warm-up 10, EMA 0.9998, checkpoint every 5 epochs, compile, 16 workers, fold 1 (757 training volumes; nnU-Net's own
validation on the 13 CTs of scroll 53997). It ran once, without a resume (23:04:58 to 06:19:58 CET, about 102 s per
epoch), and wrote `wise50.pth`, the mean of `final128.pth` and `checkpoint_final.pth` (the averaged file keeps the last
checkpoint's configuration, `3d_fullres_256b1`). `vm/ft256/wait_post_ft256.sh` then started `vm/ft256/post_ft256.sh`:
prediction of the 22 validation CTs (mirroring, step 0.5, 256³ tiles), fusion 0.5/0.5 with the 128³ member's stored
probabilities, the official scorer on the sheet-wise, hole-filled and raw labels for package 4 and for package 2 as
shipped, and `vm/ft256/r4_verdict.py` (the breakage screen, rule R4 of `docs/decision_log.md`; `vm/ft256/r4_report.txt`). On the laptop, `laptop/ft256/auto_p4.sh`
waited for the verdict and ran `laptop/ft256/b_p4.sh`: pull of the fused probabilities, merge with
`laptop/ft256/make_p1_choice.py --swap-192-config 3d_fullres_256b1` (`laptop/ft256/choice_p4.json`), a check that
everything except the 192³ slot equals package 2, and the build with `laptop/ft256/build_from_choice.sh` (SUFFIX p4).
Before ft256 existed, `laptop/ft256/dry_p4.sh` built the same path with a stand-in (ft192's `wise50.pth` relabelled as
`3d_fullres_256b1`, never published), and `laptop/ft256/mem_p4dry.sh` and `laptop/ft256/mem_member.py` measured the GPU
memory of a 256³ member in the Kaggle inference path (12.96 GiB peak allocated under a 14.5 GiB cap, against 9.19 GiB
for the 192³ member).

## Validation outputs of every package (6 Dec 2026; white paper, Appendix A)

`vm/outputs-1206/run_outputs.sh` ran the test kit (`scripts/test_model.sh`, repository copy of 6 Dec 08:19 UTC) for
packages 4, 2 and 3 from their staged archives on the VM (`kaggle-test/stage-<label>/dataset/vesuvius-sheet-assets.zip`,
SHA-256 checked against each stage's `handoff.json`): inference with the notebook's own module on the 22 validation
CTs, the official scorer on the raw and hole-filled labels, review panels, and, for packages 4 and 2, a comparison with
the package's own expected scores (`testkit.py expected` from the validation-pipeline score caches, key
`a14ee1086b6caec6`); the
log's own test_model.sh verdict compares with package 1's `configs/expected_scores.csv` first and is FAIL by design
for packages 2, 4 and 3 (docs/TESTING.md). Package 2:
PASS, 44 of 44 within 0.001. Package 4: FAIL, 42 of 44 within 0.001; 3978531923 is 0.0011 higher on both label versions
(TopoScore only: predicted b0 96 to 94; GPU non-determinism, docs/TESTING.md). Package 3 was trained on all 22 CTs, so no expected scores were registered for it and no expected-score file was
written for it. `vm/outputs-1206/finish_outputs.sh` then installed `scripts/testkit.py` with the
sheet-wise label version (SHA-256 `cf972b70…`; the repository's copy differs from it only in its usage text), re-reported package 3 with `--expected none` and scored every package's masks (package 1's
from the test kit of 5 Dec) on the sheet-wise labels.

Package 1's test kit ran on 5 Dec from `configs/final_choice.json` (`docs/TESTING.md`); `vm/outputs-1206/run_p1_archive.sh`
reran it on 6 Dec from its staged archive in the same way (records in `vm/outputs-1206/p1all-1205/`): PASS, 44 of 44
within 0.001 of package 1's expected scores. Its masks differ from those of 5 Dec in 30 to 688 voxels per CT (the
log ends with the counts); the archive's weights equal the model folders' tensor for tensor and its inference module is
byte-identical, so these are run-to-run GPU differences.

On the laptop, `laptop/outputs1206/pull_outputs.sh` pulled each output folder, `laptop/outputs1206/render_galleries.sh`
drew the tagged review galleries (package 1 in two passes, so that each panel header states whether the volume is
in-sample), and `laptop/outputs1206/collect_metrics.py` wrote the collected metrics (`docs/figures/outputs/`). The
masks, galleries and full scores are in the delivery folder (`outputs/validation/`).

## Colab jobs (fold 1: 757 / 13; the launcher checks the split)

| Job | Launch | Settings | Initial weights |
|---|---|---|---|
| branch | `colab/xfer/queue_extra2.sh` on session arm1 (3 Dec) -> `colab/xfer/colab_branch.sh.bak_1204` | `colab/jobs/branch.env`: `3d_fullres`, LR 0.0065, warm-up 10, 1500 epochs, EMA 0.99995, checkpoint every 10, 12 workers | VM EMA weights at epoch 1500 (`ema_ep1500`, SHA-256 `968f0f962d2a0e9794abdd95821eee6da8a50756e57ff5eb6ed13d1ff53dbb39`) |
| ft256b | `colab/start_ft256b.sh` -> `colab/colab_resume.sh ft256b fb1 start` (4 Dec 12:26 CET) -> `colab/xfer/job_queue.sh` -> `colab/xfer/colab_branch.sh`; never reached training: its supervisor was stopped at the 16:00 cut-off by `colab/ft256b_cutoff.sh` | `colab/jobs/ft256b.env`: `3d_fullres_256b1` (256³, batch 1), LR 0.005, warm-up 10, 250 epochs, EMA 0.9998, checkpoint every 5 | the branch's final EMA weights (`branchema_final.pth`, SHA-256 prefix `408529a5f0e30a39`) |
| ft192c | `colab/start_ft192c.sh` (armed 4 Dec 09:32 CET) -> `colab/colab_resume.sh ft192c fc1 start` -> `colab/xfer/job_queue.sh` (pre-step `colab/xfer/pre_closed_labels.sh`) -> `colab/xfer/colab_branch.sh` | `colab/jobs/ft192c.env`: `3d_fullres_192`, LR 0.005, warm-up 10, 250 epochs, EMA 0.9998, checkpoint every 5, hole-filled training labels | `final128.pth` |

The branch ran the launcher as of 3 Dec (`colab_branch.sh.bak_1204`, the content before the 4 Dec edits): it was
never restarted (supervision attached on 4 Dec 09:32 CET, 0 restarts, finished 12:18 CET). Its training settings
equal those of the current launcher with `branch.env`; the 4 Dec edits added resuming (`--c`, with the checkpoint
checks), the stall guard and the configurable checkpoint interval. The hole-filled training labels of ft192c are `closedseg701.tar`, made by
`data_prep/close_preprocessed_seg.py`. The trainer on Colab is the current one (from `code.tgz`, installed with the
shims in `colab/xfer/shims/`). Portable equivalents: `train/colab/`.

Not included: the laptop-side plumbing around the Colab command-line client (session creation, data restore from
Drive, Drive sync, checkpoint pulls and watchers). It copies data, code and checkpoints and starts `job_queue.sh`; the
training itself is defined by the files above.

## Data preparation, packaging

- Hole-filled validation labels: `data_prep/make_closed_labels.py` (portable: `tools/make_closed_labels.py`).
- Packaging: `laptop/build_from_choice.sh` pulls each checkpoint from the VM (`laptop/vm_get.sh`, SHA-256 compared on
  both ends), stages the package with the laptop's `tools/stage_private_sheet.py`, replays the notebook cell on the
  VM GPU with `vm_code/tools/stage_private_sheet.py` and scores the replayed masks on the laptop;
  `laptop/package_kaggle.sh` and `laptop/publish_kaggle.sh` are the laptop versions of `tools/final/`.
- Packages 1 and 2 (5 Dec 2026) were built with the copies in `laptop/` as they ran (VM address, drive and key
  paths redacted): `laptop/make_p1_choice.py` merges the VM's choice with the shipped post-processing and, for package
  1, puts ft192all (fold 2, `wise50.pth`) in the 192³ slot (`--swap-192-dir ... --swap-192-fold 2 --candidate
  ft192all_ens_rp --replay-ids 2770853879 2544642863`); `laptop/build_from_choice.sh` (version of 5 Dec 00:07, the one
  that built both p1-1205 and p1all-1205) packages and replays it; `laptop/ft192all_compare.sh` applied the ft192all
  swap rule on the 9 scroll-44430 CTs; `laptop/b_ft192all.sh` ran package 1's steps (VM fusion, pull with
  `laptop/pull_vm_prob.sh`, merge, same-as-package-2 check, build).

- The 5 December morning steps ran from the laptop: `laptop/p1_early.sh` pulled the VM's final inference choice and
  ran the closed-label grid v6 and the rule-1 checks, `laptop/p1_resume.sh` resumed it after the grid was paused for
  the A/B scoring, `laptop/plane_fill_check.py` checked the plane-fill amendment from the tuning cache,
  `laptop/overnight_eval.sh` prepared the comparison of the Colab and VM candidates, and `laptop/score4.sh` scored a
  probability folder with two post-processing configurations on the raw and the hole-filled labels.
- Colab sessions were set up from Google Drive with `colab/session_from_drive.sh` and `colab/restore_data.sh`
  (streamed restore with MD5 and file-list checks).

## Alignment audit (4 and 5 Dec 2026; white paper, Section 4.3)

Laptop scripts as run (`audit/`). They read `$HOME/vesuvius-work/data/val_all/manifest.csv` and the stored validation
probabilities `$HOME/vesuvius-work/prob/<model>/<id>.npy` (`p22_vm_ema_ep2800`: our EMA weights at epoch 2,800; `m7`:
the public M7 checkpoint), threshold them at 0.5, shift the mask by whole voxels (`np.roll`) and report the voxel Dice
against the label over the scored voxels of the interior.

| File | What it does | Output |
|---|---|---|
| `audit/shift_all.py` | nine offsets (none, (+1, +1, +1) and the seven offsets of −1 voxel along one, two or three axes) on the 22 validation volumes, 8-voxel margin, both models | `audit/shift_all.txt` (12:41 CET) |
| `audit/shift_big.py ID MODEL` | shifts of −4 to +4 voxels along each axis and along the diagonal, 10-voxel margin, one volume (run for `4125736882 p22_vm_ema_ep2800`) | printed only; re-run on 4 Dec 16:40 CET with the same inputs: `audit/shift_big_out.txt` (also volume 2626593634) |
| `audit/ct_under.py ID DZ,DY,DX` | mean CT intensity under the label, under M7's mask, under our mask and under our mask shifted (volume 2626593634) | printed only; re-run on 4 Dec 16:40 CET with the same inputs for four offsets: `audit/ct_under_out.txt` |
| `audit/insample/run.sh` | predicts four training volumes, one per training scroll, with both models (laptop GPU, no mirroring), then runs `audit/insample/shift_insample.py` (the 27 offsets within one voxel per axis plus ±2 and ±3 voxels along each axis, 10-voxel margin) | `audit/insample/out.txt` (13:16 CET) |
| `audit/shift_final.py MANIFEST DIR...` | the method of `shift_all.py` with the probability folders as arguments; run on 5 Dec for the validation probabilities of package 1 (`vm_ft192all_ens_rp22`) and package 2 (`vm_ens_tta`), both mirrored, step 0.5, fused 0.5 / 0.5 | `audit/shift_final_out.txt` (5 Dec, 10:46 CET) |
| `audit/insample_final/run.sh` | the in-sample check with package 1's weights: both members predicted mirrored at step 0.5 on the same four training volumes, fused 0.5 / 0.5, then `audit/insample/shift_insample.py` on the fusion, each member and the 4 Dec M7 predictions | `audit/insample_final/out.txt` (5 Dec, 10:47 CET) |

## Package-2 candidates (5 Dec 2026; white paper, Section 5.6)

[weekend/README.md](weekend/README.md): the scripts behind every candidate scored on 5 December (runner-up sheet
fitting, the cheap operations from the write-ups, ridge thinning, bridge cut, homotopic peel, larger inference tiles),
the sheet-wise labels and the label checks, and every per-volume score. None passed its pre-registered bar; no
shipped code depends on them (`tools/make_minfix_labels.py` is the portable version of the label script).

## Sealed reserve and external check (5 and 7 Dec 2026; white paper, Section 9.4)

- `sealed7/` (see `sealed7/README.md`): the one-time audit of the 7 sealed volumes of scroll 44430, opened once after
  both packages were frozen and submitted: packages 1 and 2 and the M7 reference.
- `ext106/` (see `ext106/README.md`): the report-only runs on the 106 labelled organiser volumes, one per package after
  its Kaggle decision, and the M7 reference; the kit that ran them is in `ext106/kit/`.

## Module versions: VM (as run) and shipped

| Module | VM, MD5 | Shipped, MD5 of the source | What the shipped version adds |
|---|---|---|---|
| `nnunet_comparison/tune_postprocess.py` | `0726d154` (`vm_code/`) | `274c18bd` | grid `v6` (closing and hole-filling steps); grids up to `v5` unchanged |
| `nnunet_comparison/kaggle_sheet_inference.py` | `0a5e6bb2` (`vm_code/`) | `0826629c` | recipe option `"fusion": "logit"` |
| `nnunet_comparison/fuse_probs.py` | `4c693383` (`vm_code/`) | `56fd210d` | `--mode logit` |
| `tools/stage_private_sheet.py` | `9e4fd7ad` (`vm_code/`, the VM replay copy, before the redaction above) | `72d3b46d` | `--fusion`, `--credit`, `--notice`, `--suffix`; in this repository also the `SHEET_WHEELHOUSE` override |

All other modules that the runs import are byte-identical on the laptop, the VM and in `code.tgz` (MD5 compared on
4 Dec). `code.tgz` also holds an older `tune_postprocess.py` (MD5 `f36900f5`); the Colab jobs do not import it (they
use the trainer and `sheet_predict`).
