# ext106 kit: report-only scoring of a frozen package on the 106 organizer volumes

Binding rule (logs/decision_bar.md, 4 Dec 16:20): nothing reads `/root/vesuvius-work/data/organizer106_reportonly`
before the freeze (Sat 5 Dec 13:00). After the freeze it is scored ONCE for each frozen package and for M7, and the
result is reported as an external check. It never chooses, tunes or swaps anything.

The kit enforces the freeze: a real run (also `--attempt N`) is refused before Sat 5 Dec 2026 13:00 CET (epoch
1796472000), and also afterwards unless LABEL is a frozen package, i.e. the first word of a line of
`~/vesuvius-work/scratch/ext106/frozen_packages.txt` (`#` starts a comment), or `EXT106_FROZEN=1` is set on purpose.
The driver checks this before any VM contact and writes the result into the run's kit (`kit/frozen_gate.txt`); the VM
runner checks the time and that record again before it touches the organizer folder. `--check` prints both gates and
still exits 0 (its last line says when a real run would be refused now). `--test` (2 non-sealed validation CTs) is
allowed at any time.

## Files

| file | role |
|---|---|
| `ext106.sh` | laptop driver: pre-checks, seal (atomic claim on the VM), per-run kit copy, detached VM start, wait loop, pull, checksum check on the laptop copy, `--copy-stage` |
| `ext106_vm.sh` | VM runner (copied into `RUN/kit/` for each run): data check, preflight, GPU replay of the staged notebook, masks, hole-filled labels, official scorer on raw and hole-filled labels, record, seal |
| `ext106_helper.py` | helper for both sides: preflight (label checks, uint8 copies), scorer count from free memory, ETA, split/merge, GPU peaks, record and summary, checksum lists, run state (liveness, progress, dead-run marking), the pull exclusions |
| `stage_m7only.sh`, `build_m7only.py` | build or check the M7-only package (laptop stage `~/vesuvius-work/kaggle/stage-m7only-1204b`), then copy it to the VM |
| `frozen_packages.txt` | written by the operator after the freeze: the frozen packages, one LABEL per line (first word; `#` comment); not shipped with the kit |
| `tests/test_ext106_kit.py` | tests on synthetic data (no VM, no GPU, no organizer or sealed data, no score.lock) |
| `*.bak_1204h`, `*.bak_1204i` | the versions before the 4 Dec evening fixes and before the 22:45 fixes |

## Saturday commands (after the freeze)

```
K=~/vesuvius-work/scratch/ext106
# 0. after the freeze: record each frozen package (and the M7-only package) once, one LABEL per line
echo "p1-1205   # P1, frozen Sat 5 Dec" >> $K/frozen_packages.txt
# 1. read-only pre-check (F:, freeze gate, complete stage on the VM, seal, retry rule); nothing claimed or started
$K/ext106.sh p1-1205 --check
# 2. optional, needs the VM GPU for ~2 min: the same code path on the 2 non-sealed validation CTs, with the laptop
#    scorer under logs/score.lock (per-volume tolerance 1e-6)
$K/ext106.sh p1-1205 --test
# 3. the report run (detached; the VM job keeps running if the laptop or the connection drops)
setsid nohup $K/ext106.sh p1-1205 > ~/vesuvius-work/logs/ext106_p1-1205.out 2>&1 < /dev/null &
# re-attach to a started run (waits, pulls, verifies)
$K/ext106.sh --pull /root/vesuvius-work/ext106/p1-1205
# technical retry, only after a failed attempt with no live process (the failed attempt stays on record)
$K/ext106.sh p1-1205 --attempt 2
```

M7-only package (credited to the 1st-place team; never uploaded or submitted):

```
$K/stage_m7only.sh            # checks the laptop stage m7only-1204b, copies it to the VM (kaggle-test/stage-m7only-1204b)
echo "m7only-1204b   # M7, report-only" >> $K/frozen_packages.txt
$K/ext106.sh m7only-1204b --check
setsid nohup $K/ext106.sh m7only-1204b > ~/vesuvius-work/logs/ext106_m7only-1204b.out 2>&1 < /dev/null &
```

`stage-m7only-1204` (built earlier with the stock introduction of a fused package of our own weights) is refused by
`stage_m7only.sh` and by `ext106.sh LABEL --copy-stage` (which runs the same check for every `m7only*` label and every
package whose models are all the public checkpoint), and must not be used. `m7only-1204b` differs from it only in the
label and the notebook introduction: 23 of the 25 archive members are identical; `recipe.json` and the inventory
`vesuvius-sheet-assets.json` differ only in the label and in `recipe.json`'s size and SHA-256; same code cell apart from
the embedded hashes.

The default credit sentence (`stage_m7only.sh` line 17) names surface_m7_nnunet and the 1st-place team without saying
that it is the only model, so it fits both the M7-only package and the own + M7 package (`CREDIT=...` overrides it).

Options: `--workers N` (1-8, default 4; capped by free memory), `--poll S` (5-3600 s, default 60, 15 with `--test`), `--check`, `--test`,
`--attempt N` (1-9), `--pull VM_RUN_DIR`, `--copy-stage`. `ext106.sh -h` prints the full help.

## What the driver refuses

- F: not mounted (`<drive-mount>`, `<marker-file>`, `runs/`): nothing is claimed, started or written. F: is checked again before
  the pulled results are copied there; if it is gone by then, the pulled copy stays in `~/vesuvius-work/tmp/ext106-pull/`
  and the message gives the commands to finish the copy later.
- A real run before the freeze, or of a label that is not a frozen package (see above), checked before any VM contact.
- A label without a complete VM stage (`kaggle-test/stage-LABEL` with the archive, `kernel/papyrus-surface-detection.ipynb`
  and `handoff.json`). Example: the VM's `stage-vm300` (built 4 Dec 08:23) holds only the older notebook name, which the
  current replay tool does not read; rebuild such a package with `vm/build_from_choice.sh`.
- A second report of a label (VM `ext106/LABEL` or F: `runs/ext106/LABEL` exists), and any `dry*`/`test*`/`rehears*`
  label in real mode, also with `--check`.
- `--attempt N` unless attempt N-1 exists, is not complete, and has no live process. A live attempt is refused (use
  `--pull`). An attempt that still says "running" with no live process and no file change for 10 min is marked failed
  first, then retried.

## Run state and failure handling

- `RUN/PID`: runner pid, boot id, start time and session. Alive = the same boot and start time (a reused pid does not
  count), or any other process of the runner's session is alive.
- `RUN/STATUS`: `running <stage>`, `complete`, or `failed <stage>: <reason>`. An EXIT trap marks a runner that stops
  without a verdict as `failed <stage>: terminated (exit N)`.
- The wait loop prints progress (masks written k/n during the replay; volumes scored k/n during scoring). It marks the
  run `failed <stage>: VM process gone (...)` when no process is alive and nothing changed for 10 min (killed, OOM,
  reboot), then pulls what exists.
- The GPU sampler stops at the end of the replay, or as soon as its runner is gone.
- Each run gets its own kit copy in `RUN/kit/`; concurrent runs share nothing. The driver reads the run state and the
  pull exclusions with that copy's helper, so editing the laptop kit while a run is going (or pulling it later with a
  newer kit) cannot break the laptop checksum check. Run folders without a kit copy use the laptop kit's helper.

## Results and checksums

- VM: `/root/vesuvius-work/ext106/LABEL[.attemptN]/` (test mode: `ext106-dry/LABEL-<UTC stamp>/`).
- Laptop: `<project-drive>/runs/ext106/...` (test mode: `runs/ext106-dry/...`), pulled without the input links, the
  unpacked masks, the label TIFFs, temporary and cache folders.
- `RESULTS.sha256` (relative paths) lists every pulled file except `STATUS` and `run.log`, which change after the seal.
  `RESULTS_vm_only.sha256` lists the masks and label TIFFs that stay on the VM. Both are written last and verified on the
  VM; the driver verifies `RESULTS.sha256` again on the F: copy (`laptop_verify.txt`). Check by hand:
  `cd <run folder> && sha256sum -c RESULTS.sha256` (VM only, also `sha256sum -c RESULTS_vm_only.sha256`).
- `SUMMARY.txt` and `record.json`: package and data identity, scores on raw and hole-filled labels, times per stage,
  GPU peaks, scorer count, warnings (uint8 label copies, reduced scorer count). They are written before the seal, so
  `record.json` says `"status": "finalized; ..."`: the run is complete only if `STATUS` says `complete`.
- The builder's dry runs of 4 Dec (`ext106-dry/dry-p1-1204e-20261204-185500` and `dry-p1r-1204e-20261204-185126`, on
  the VM and on F:) were sealed by the pre-fix kit; `NOTE_checksums.txt` in each folder gives the command that verifies
  them. Runs made with the fixed kit verify with a plain `sha256sum -c RESULTS.sha256`.

## Memory, ETA and labels

- Scorer processes: at most 70% of MemAvailable / (170 B x voxels of the largest volume), at least 1, checked again
  before each scoring pass. The run fails right after the preflight (before the GPU replay) if one scorer would need
  more than 90% of MemAvailable, and again before each scoring pass.
- ETA (preflight and run.log) from the real volume shapes, the scorer count and the package (models, mirroring), with the
  4 Dec dry-run rates, or the measured rates of the newest complete `--test` run of the same label.
- A label the scorer's reader cannot decode (for example LERC) or that is not uint8 is copied to a zlib uint8 TIFF in
  `labels-u8/`; the copy is read back with the scorer's reader and must equal the original. Values other than 0/1/2 or a
  shape that differs from the image stop the run.

## Tests

```
cd <project-drive> && source tools/env.sh
PYTHONDONTWRITEBYTECODE=1 ~/vesuvius-work/venv/bin/python -B -m pytest -q -p no:cacheprovider \
  --basetemp <an empty scratch folder> ~/vesuvius-work/scratch/ext106/tests/test_ext106_kit.py
```

32 tests, ~4.5 min. They need `~/vesuvius-work/venv`, `~/vesuvius-work/final-repo` and the laptop metric venv
(`<project-drive>/work/metric`). The end-to-end tests run the real driver and runner against a local sandbox
(`EXT106_SANDBOX`: a local stand-in for ssh, a replay stand-in, a GPU-query stand-in, 106 tiny synthetic volumes, its
own `frozen_packages.txt`) and the real official scorer. `EXT106_KIT=<folder>` tests another copy of the kit.
`EXT106_SANDBOX`, `EXT106_FMOUNT`, `EXT106_DEAD_AFTER`, `EXT106_VMROOT` and `EXT106_FREEZE_EPOCH` are for tests only;
`EXT106_FREEZE_EPOCH` has an effect only together with `EXT106_SANDBOX` (driver) or `EXT106_VMROOT` (VM runner).

No bytecode: every python call of the kit runs with `PYTHONDONTWRITEBYTECODE=1` (exported by `ext106.sh`,
`ext106_vm.sh` and `stage_m7only.sh`) and `-B`, and `build_m7only.py` loads the project's `tools/stage_private_sheet.py`
without caching it, so nothing writes `__pycache__` into `<project-drive>`. The tests set the same for every
subprocess.

Not covered by the tests: the real GPU replay and the real organizer volumes (sealed until the freeze).
