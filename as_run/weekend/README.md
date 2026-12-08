# Package-2 candidates of 5 December 2026 (white paper Section 5.6)

Exact copies of the scripts that produced the candidates scored on 5 December, with the redactions of `as_run/README.md`
(home folder `<home>`, project drive `<project-drive>`, VM address `<vm-host>`); `redactions.txt` lists the SHA-256 of
each original before redaction. The copies are records, not entry points: they use the laptop (`~/vesuvius-work`) and
VM (`/root/vesuvius-work`) layouts. The rules that governed them are in `docs/decision_log.md` (5 December, 11:26 onwards).

Every arm uses package 2's validation probabilities (`prob/ens_tta`, the 0.5/0.5 mean of the mirrored 128³ snapshot
average and the mirrored 192³ interpolation) and package 2's frozen post-processing (`kaggle/post-p1-1205.json`, key
`a14ee1086b6caec6`), and is paired against that post-processing on the 22 validation volumes. Scores are from the
official v15 scorer. `scores/weekend_scores.csv` holds every per-volume score (arm, label version, volume, scroll, v15,
TopoScore, Surface Dice, VOI score); label versions: `closed` = hole-filled (one global 3×3×3 closing,
`tools/make_closed_labels.py`), `minfix` = sheet-wise (`tools/make_minfix_labels.py`, as-run copy
`scripts/make_minfix_labels.py`). The rows `package 1 as submitted` are for reference only: package 1's 192³ member
was trained with scroll 53997, so its 13 volumes of that scroll are in-sample for it; only its 9 scroll-44430 volumes
are unseen.

| Arm | Scripts | Where it ran |
| --- | --- | --- |
| Runner-up global interpolation (`rg_base`, `rg_pub`), add-only (`rg_union`), gated (`rg_gate`) | `gen_rg.py`, `sheet_fit.py`, `gate_rg.py`, `score_masks.py`, `run_rg.sh`, `run_vm_rg.sh`, `score_union.sh`, `score_gate.sh` | laptop masks, laptop and VM scoring |
| Runner-up local patch fitting (`rgl_base`, `rgl_pub`), add-only (`rgl_union`) | `gen_rgl.py`, `rg_local.py`, `score_masks.py` | VM |
| Face-shell blanking, per-octant piece removal, Gaussian re-threshold, log-odds fusion (`x_*`) | `try_extra3.py`, `run_vm_extra.sh`, `run_vm_logit.sh` | VM |
| Ridge thinning (`ridge_r1`, `ridge_r15`) | `try_extra3.py` (op `ridge`), `run_ridge.sh`, `run_vm_rescore.sh` | laptop (hole-filled), VM (sheet-wise) |
| Bridge cut (`split_0.7`, `split_0.8`) | `split07.json`, `split08.json`, `try_pp.sh`, `run_vm_rescore.sh` | laptop (hole-filled), VM (sheet-wise) |
| Homotopic peel (`hpeel_<tau>_<layers>`) | `homotopic_peel.py`, `simple_lut.py`, `test_homotopic_peel.py`, `try_extra3.py` (op `hpeel`), `run_vm_hpeel.sh` | VM |
| Larger inference tiles (`tile_A`, `tile_B`, `tile_C`); package 1's 192³ member at 256³ on scroll 44430 for the confirmation step | `sheet_predict_tile.py`, `run_vm_tiles.sh`, `run_vm_ft192all_t256.sh`, `run_vm_tile_confirm.sh` (arm C, report-only after the decision) | VM (A100) |
| Sheet-wise labels and the label checks | `make_minfix_labels.py`, `minfix_merge_check.py`, `closed_merge_check.py`, `run_vm_minfix.sh`, `score_minfix.sh` | laptop, VM |
| Diagnosis: Betti counts before and after the scorer's blanking, sheet thickness | `betti_diag.py`, `betti_trunc.py`, `thick.py`, `thick2.py` | laptop |
| Pairing (paired mean, better/worse volumes, per-term and per-scroll changes) | `winners.py` | laptop |
| Per-volume score table of this folder | `export_weekend_scores.py` | laptop |

The homotopic peel's lookup table (`simple_lut_626_266.npy`, 8 MiB, bit-packed, SHA-256
`842c2667a236236082a53959ff48f43f215166ace15a0eefd3a55dcc12184ec9`) is not stored here: `python simple_lut.py build
OUT.npy` regenerates it (numba) and `python simple_lut.py check OUT.npy` repeats the brute-force check.
