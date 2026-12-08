# Review panels of the final model (package 1)

These panels show package 1 (p1all-1205, `configs/final_choice.json`) on the 22 validation volumes. They are drawn from
the masks that `scripts/test_model.sh --workers 8` wrote on the VM on 5 December 2026 (fresh inference with the
notebook's inference module; 44 of 44 score comparisons within 0.001, `docs/TESTING.md`). No post-processing is
applied when drawing: each panel shows the deployed mask. Every panel's header states the official scores of exactly
that mask, and two checks passed on every volume: the label drawn is the label version that was scored (its true
Betti counts equal the scorer's), and the predicted Betti counts of the drawn mask equal those of the scored mask.

| Folder | Labels | Contents |
|---|---|---|
| `hole-filled/` | hole-filled (`tools/make_closed_labels.py`) | gallery of all 22 volumes (`index.html`, `index.md`, `summary.txt`, `volumes.csv`, thumbnails); full-size panels of 5 volumes |
| `raw/` | original | the same gallery; thumbnails only |

Full-size panels in this repository: the median volume of scroll 53997 (3978531923, in-sample for package 1's 192³
member, which was trained on scroll 53997) and, from scroll 44430, which neither submitted package saw, the best (3545147380),
the median (2770853879) and the worst volume (572077733), plus 2544642863. In the galleries the other volumes link to
their thumbnails. All 88 full-size panels (22 volumes, 2 label versions, with and without the M7 comparison) are in
the release archive `panels-final-1205.zip` and on the VM in `/root/vesuvius-work/results/panels-final-1205/`;
`scripts/test_model.sh` draws the panels of package 1 (without the M7 comparison) on every run.

Each `<id>_vs_M7.png` shows M7 (`scrollprize/surface_m7_nnunet`, Apache-2.0), the nnU-Net component of the
competition's 1st-place solution (see NOTICE), on the same slices, post-processed with package 1's configuration.
M7 was trained on all 22 volumes, so its panels and scores are in-sample.

Legend of every panel: teal surface (in the error map: correct), orange extra (false positive), yellow missed (false
negative), purple unlabelled (not scored), light purple predicted inside the unlabelled region.

Command (laptop, from the repository root; `<test-out>` is the VM test's output folder):

    python tools/render_review.py --manifest data/val_closed/manifest.csv --masks <test-out>/masks \
        --out review-final/hole-filled --tag "Package 1 (p1all-1205), deployed masks of the VM test" \
        --name "package 1" --scores <test-out>/panel_scores_hole-filled.csv --labels hole-filled \
        --compare-prob prob/m7 --compare-config configs/postprocess/m7_med9_lut_d2k.json --compare-name M7 \
        --compare-scores post/m7_p1-1205_closed:configs/postprocess/m7_med9_lut_d2k.json

and the same with `data/val_all/manifest.csv`, `--labels raw`, `panel_scores_raw.csv` and `post/m7_p1-1205_raw`.
