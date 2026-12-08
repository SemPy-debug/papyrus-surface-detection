# Speaker notes: Finding papyrus surfaces in micro-CT

Deck: `docs/slides/slides.html` (21 slides + 3 backup slides, 16:9). Talk: about 19 minutes, questions during the
talk, 30 minutes in total. The timings below add up to 18:50, which leaves room for questions; slides marked
*(short)* can be cut to one sentence if questions run long.

## Building the PDF

```bash
python docs/slides/build_slides.py --out docs/slides/slides.pdf                  # draft: placeholders highlighted
python docs/slides/build_slides.py --values docs/slides/values.json --strict \
       --out docs/slides/slides.pdf                                             # final: fails if any is left
python docs/slides/build_slides.py --list-placeholders                           # which slide uses which key
```

- Printer: headless Chrome, as for the white paper. From WSL the script uses Windows Chrome
  (`C:\Program Files\Google\Chrome\Application\chrome.exe`); on Linux pass `--chrome /usr/bin/chromium` (other
  fonts: check the layout again). Each build uses its own temporary Chrome profile.
- Checks: one PDF page per slide, and no slide whose content leaves the slide, runs into the footer or is clipped
  (such a slide gets a red `LAYOUT-CHECK-FAILED` line, and the build exits with status 2).
- Charts are drawn by `build_slides.py` from the sourced numbers at the top of that file. The task figure comes from
  `make_task_figure.py` (validation volume 3978531923, slice z = 160); the review panel on slide 15 from
  `make_panel_figure.py` (the training loop's panel of the same volume, EMA weights at epoch 2800). Both scripts
  document their inputs.

### The values file

A JSON object. Text or numbers are inserted as text; an object with `img` inserts a picture (path relative to the
JSON file); an object with `html` is inserted as written (for example a list). Keys that the deck
does not use are reported. Once all placeholders of a slide are filled, its "Placeholder slide" note disappears.

```json
{
  "FINAL_V15_CLOSED": "<v15 of the shipped package, 22 volumes, hole-filled labels>",
  "FIG_PANELS_FINAL": {"img": "../figures/<final panel figure>.png", "alt": "Best, median and worst validation volume"},
  "FINAL128_EMA_V15": "<epoch-4000 EMA v15, same protocol as the chart>"
}
```

`FINAL128_EMA_V15` also adds the epoch-4000 point to the chart on slide 7 (it must then be a plain number).

## Talk track

### 1. Title (0:20)
Who I am, what the task is: find every papyrus surface in micro-CT volumes of carbonised scrolls. One sentence on the
result once it is known: package 1 scored 0.61368, rank equivalent 11 of 1,391 (1st place: 0.62702). Add that it is a late submission, not ranked, with the credits of
slide 18.

### 2. Segment every papyrus surface as a thin 3-D sheet (1:20)
- Point at the two images: the orange label sheets are thin (1.5–2.2 voxels on average on scroll 53997); the blue
  area is unlabelled.
- The score is not a voxel overlap: 30% topology, 35% surface distance within 2 voxels, 35% how well the sheets are
  separated (VOI score = 1 / (1 + 0.3 · VOI), the scorer's setting).
- Unlabelled voxels and a 3-voxel shell at every face are set to background in both masks before scoring, which matters
  on the next slide.

### 3. Reading the scorer (1:20)
- We read the scorer before training. Four findings shaped every later choice.
- The tunnel term: with no true tunnel in an octant, even one predicted tunnel caps that dimension at 0.33. The
  reference model predicted 1,359 tunnels against 37 true ones on 13 volumes.
- Edge contacts: the scorer's foreground is 6-connected, so voxels that touch only at an edge or a corner are not
  connected, and the background passes between them. A thin oblique sheet is full of such contacts, so the scorer
  records spurious tunnels and splits. The 1st-place plug table repairs exactly this (diagram).
- The blanking of unlabelled voxels cuts predicted sheets into fragments that cannot be seen at test time.
- VOI loss comes mostly from voxel disagreement at the sheet edges, not from merges: a model in which only the
  sheet edges are wrong explains 86–103% of it in all 13 volumes.
- Tool: an exact feature counter (`topo_proxy.py`) to screen ideas in seconds; every decision still uses the official
  scorer.

### 4. Validation on two scrolls that training never sees (0:50)
- Split by scroll, not by volume: volumes of one scroll share texture and geometry, so a random split overstates the
  score.
- 757 training volumes from four scrolls; 22 validation volumes from two other scrolls; 7 sealed for one final audit.
- Exception: package 1's 192³ member was retrained after the selection on 770 volumes, adding the 13 of scroll 53997,
  so for package 1 only the 9 + 7 volumes of scroll 44430 are unseen (slide 16).
- Honest cost: the held-out scrolls are the two smallest, so 22 volumes is a small validation set.
- M7 (the 1st-place checkpoint) was trained on all 786, so its numbers on our validation volumes are in-sample. It is
  a reference, never a selection signal.

### 5. Approach overview (0:50)
- Three lanes: train, select, infer. One strong network rather than many weak ones.
- Principles: sample efficiency first (the laptop phase), then scale (the A100), and measure before deciding.
- Shipped: 0.5 / 0.5 probability mean of the 128³ snapshot average and the 192³ weight interpolation, mirrored, post-processing hysteresis 0.5 / 0.3, dust 2,000, 9 majority passes, plug table, dust 2,000.

### 6. Self-supervised encoder (0:45) *(short)*
- Why: at the start the only GPU was a laptop GPU. The OpenMind authors report that an MAE-pretrained ResEnc-L beats
  random initialisation after 150 instead of 1,000 epochs.
- Say the caveat yourself: pretrained on brain MRI, and no random-initialisation control here. It is listed under
  next steps.

### 7. Training at scale (1:00)
- Same recipe as nnU-Net's ResEnc-L preset with 128³ patches; 230 epochs on the laptop (under an 1,800-epoch
  schedule), then the A100 at about 32 s per epoch of wall-clock time (nnU-Net's own timer: median 30.6 s) to the
  winners' 4,000 epochs. Only the epoch budget changed (and the number of loader workers); moving the end of the poly
  decay raised the learning rate at the switch from 0.0090 to 0.0095.
- Weight EMA from epoch 530: +0.041 at epoch 600 on 4 check volumes, nearly free.
- Chart: flat from epoch 600 to 1,500, higher at 2,800 as the learning rate decays. Epoch 4,000: 0.5094.
- Rule: no mid-run changes to the main run (small plausible gains did not justify the risk without a control).

### 8. Fine-tunes: patch size (1:00)
- 40-epoch proxies from the same weights: a larger patch (192³) gained +0.0127, above the +0.0089 bar; a second
  learning-rate cycle at 128³ only +0.0032; a lower learning rate lost −0.0108.
- Why 192³ first: the first memory test showed 20.9 GiB for 256³ tiles, more than a T4. That was the first-call peak;
  the steady state is 8.7 GiB, and a hosted T4 run with 256³ tiles later completed. A 256³ fine-tune of a Colab branch
  (ft256b) was a candidate too, with 192³ inference tiles as the fallback. It did not run: no Colab A100 or G4 session
  got through setup before its pre-registered cut-off (4 Dec, 16:00 CET), which kept the slot for ft192c.
- Result of the full 192³ fine-tune: +0.0046 (12 of 22 volumes better; 15 majority passes, raw labels); halfway between the 128³ and 192³ weights a further +0.0074 (16 of 22). Still 0.012 below the mirrored 128³ snapshot average (slide 16).

### 9. Hole-filled labels (0:50)
- The organisers re-issued the hidden-test labels with holes filled; the training labels still have them.
- We fill the validation labels with the 3×3×3 closing participants proposed, tune post-processing on them, and report
  raw-label scores next to them.
- 192³ fine-tune on filled training labels: Trained on Colab and rejected: −0.0117 (8 of 22 better) and −0.0105 (11 of 22) against the raw-label fine-tune, hole-filled labels.
- Caveat: one global closing also joins touching sheets (18 of 22 validation labels; it added tunnels in 8), so on
  5 December we rebuilt the labels sheet by sheet (no merges); results are reported on all three label versions.

### 10. Post-processing (1:00)
- Each step is kept only if it raises the official metric; numbers are the gain over the step before (screened on M7
  probabilities, 13 volumes; absolute values optimistic, ranking useful).
- Credit the sources while pointing at the bars: hysteresis (public baseline, 12th), majority filter (10th, 13th,
  18th), plug table and dust (1st place).
- Gains are lumpy: the majority filter's +0.014 falls to +0.005 without its largest single-volume change, which is
  why the next slide exists.
- For our model the settings were searched again on the 22 held-out volumes: hysteresis 0.5 / 0.3, dust 2,000, 9 majority passes, plug table, dust 2,000.

### 11. Decision rules and seed noise (1:10)
- Three runs of the identical recipe differ by up to 0.004 on the mean, per-volume SD about 0.02, so a paired
  difference has SE ≈ 0.0045, and one run against one control needs +0.0089.
- Rules were written before the results (timestamps in the decision log): gain, breadth (14 of 22, both scrolls,
  without the largest change), mechanism (the error the change targets must go down), safety (switch off by default).
- The fine-tune candidates (ft192c, and ft256b, which did not run) have their own pre-registered rules: more than
  +0.003 on both settings and at least 13 of 22 volumes better (slide 9).
- Example: the squeeze augmentation got an ACCEPT from the paired robust rule (+0.0017, 12 of 22 better) and still
  failed the bar; with no real effect that rule accepts about 30% of comparisons.

### 12. What did not work (0:45) *(short)*
Pick two rows: the gap-weighted loss (stopped for futility at epoch 39: saves GPU days) and the stricter thresholds
(TopoScore up, Surface Dice down by more, −0.0227: post-processing is saturated, the model is the lever).

### 13. The last day: label-free ideas against a fixed bar (0:45)
- On 5 December the second Kaggle slot was held open for ideas from the write-ups, the forum and our diagnosis; each
  had to clear a bar fixed before the first results (+0.005 paired, 14 of 22 better, both scrolls, Kaggle time); its
  labels were switched once, at 12:14, before any score on the new labels.
- The diagnosis is the take-away: most scored tunnels and fragments are created when the scorer blanks unlabelled
  voxels (median 14 tunnels before, 115 after), and our sheets are about one voxel thicker than labelled.
- The homotopic peel thins only where topology cannot change and still loses: a thinner sheet keeps its own topology
  but fragments where the unlabelled band is blanked. Larger inference tiles came closest: +0.0059 with only the 192³
  member at 256³ tiles, but 13 of 22 volumes improved and scroll 44430 lost, so the bar held and package 2 went in
  unchanged.
- The labels had to be fixed first: the participants' global closing joins sheets in 18 of 22 labels.

### 14. Deployment (0:50)
- Offline Kaggle notebook, two T4s, at most 9 h for about 120 volumes. One private input checked by SHA-256, pinned
  wheels, one shard per GPU, a time guard that drops mirroring if needed.
- The first hosted run failed because the image lacks ensurepip; the environment is now created without pip.
- Replay check: the frozen package 1, run through the notebook's inference on the VM GPU, on two unseen volumes of
  scroll 44430: 399 and 212 voxels differ from the validated masks (Dice 0.99994 or higher); raw-label v15 0.442877
  vs 0.443050 and 0.491460 vs 0.491456 (within 0.0002). Package 2's replay is within 0.000003.
- Packages: 1 = 128³ + 192³ ensemble, 192³ member retrained on 770 volumes (all 786 public training volumes except the 16 of scroll 44430) (241 s per volume); 2 = the same ensemble with the 192³ member trained without the validation volumes (230 s per volume).

### 15. Visual check (0:40) *(short)*
- Point at the error map: red bands between the yellow labelled sheets are extra layers; in the sheets column one
  colour running across several sheets is a merge. (This panel has the training loop's colours: yellow correct, red
  extra, cyan missed. The shipped `tools/render_review.py` and the final panels on slide 17 use teal correct, orange
  extra, yellow missed, purple unlabelled.)
- Panels show where the errors are; a separate pass tries to refute each failure type; the exact counts say what each
  costs.
- What it changed: no thickness tuning, no border fix (+0.005 at most), and the conclusion that the model, not
  post-processing, is the lever.

### 16. Results on the 22 held-out volumes (1:30)
- Read the table from top to bottom: the 128³ choice, the 192³ choice, their ensemble (package 2), and package 1,
  whose retrained 192³ member makes 13 of the 22 volumes in-sample. "Better" counts the volumes better than the
  comparator: 192³ against 128³; the ensemble against 128³, the stronger single model; package 1 against package 2
  on the 9 unseen volumes of scroll 44430 only.
- Validation configuration (package 2; by the rule fixed before the retraining also package 1's validation figure):
  0.5305 on hole-filled labels (0.5308 raw). Per scroll: 53997 0.5713, 44430
  0.4717. Package 1 as submitted: 0.5432 (13 volumes in-sample), 0.4705 on scroll 44430.
- M7 in-sample: 0.6561. Do not present the gap to M7 as a test-set gap: M7 has seen these volumes.
- Last row, package 4: a 256³ fine-tune in place of the 192³ member, registered after both private scores. The local
  check was a breakage screen, not a gain test: +0.0049 hole-filled and 15 of 22 better, but +0.0005 without
  1642047701, which alone gains +0.098. Its member also predicts with 256³ tiles: arm C of slide 13 (package 2's own
  192³ member at 256³ tiles, no retraining) moved the sheet-wise mean by the same +0.0059 as package 4, so validation
  cannot separate training patch from tile size.
- Sealed reserve, opened once after the freeze: package 1 0.4592, package 2 0.4614 (raw labels; validation on the same scroll: 0.468 and 0.469). M7 scored 0.648 there, but it was trained on those volumes.

### 17. What the shipped masks look like (1:00)
The panel is volume 2770853879, the median of scroll 44430, which neither package 1 nor package 2 saw: v15 0.448 here (M7 0.623, in-sample). Best and worst of the 9: 0.652 (3545147380) and 0.342 (572077733). All 22 volumes: docs/figures/review-final. Point at
sheets drawn thicker and one voxel off (orange beside yellow), an extra layer, a merge and fragments. Legend of these panels: teal correct, orange extra (false positive), yellow missed (false
negative), purple unlabelled.

### 18. Kaggle late submissions (1:00)
- Package 1 (our model): public 0.58107, private 0.61368; rank equivalent 11 of 1,391 (top 0.8%).
- Package 2 differs only in the 192³ member, so the two packages were registered as the one available measurement of
  what adding the 13 volumes of scroll 53997 to its training changes on the hidden test set. A difference within 0.004
  (two standard errors of run-to-run noise on the private board, `docs/claims.md`) cannot be told from noise. A
  participant's probe of the hidden test lists no scroll-53997 volume, so a near-zero difference was expected; it says
  little about what added scrolls buy. All our submissions use our own models only; the credited M7 fusion (M7 0.7 +
  own 0.3) was prepared and replayed but not submitted.
- Late submissions, made after the competition closed; not ranked. The post-processing contains the 1st-place team's
  2×2×2 plug lookup table (Apache-2.0), credited. The encoder was initialised from the OpenMind MAE checkpoint
  (CC-BY-4.0). The winners' private score was 0.62702.
- Package 4 (a 256³ fine-tune in place of the 192³ member, registered after both private scores), submitted on 7 Dec
  before its cut-off (moved once, on 6 Dec, while Kaggle's GPU queue held the check run): public 0.57435, private
  0.61387, rank equivalent 11; package 4 minus package 2: +0.00117, inside the 0.004 run-to-run band. It scored
  0.00019 higher than package 1 (inside the band, at the same rank equivalent); package 1 stays the pre-declared
  headline.
- If asked about package 3 (no slide shows it): package 1 with its 192³ member retrained on all 786 public volumes.
  Its rule, registered before either private score was known, submitted it only if P1 − P2 exceeded 0.004; P1 − P2 =
  +0.00098, so it was not submitted (white paper, Section 9.5).

### 19. Limitations and the alignment finding (1:00)
- On the 9 volumes of scroll 44430 our masks fit best after a one-voxel shift along every axis; on training scrolls
  they are close to aligned, and M7 is aligned everywhere. So it is not an inference bug but a generalisation or
  label-convention effect on unseen scrolls. The frozen packages keep it: the same one-voxel shift is best on all 9
  volumes of scroll 44430 (voxel Dice +0.032 for package 2, +0.038 for package 1).
- Then the list: one seed per arm, small validation set used for many choices, M7 in-sample, encoder not measured,
  hole-filled labels are our reconstruction, and late submissions use knowledge the competitors did not have.
- If asked which reductions in quality were deliberate: two scrolls held out of training,
  one fold and one seed per configuration, fixed post-processing yardsticks for model comparisons, M7 only as a
  credited reference, closing dropped before mirroring when time is short, short pilots for loss changes (white
  paper, Section 8).

### 20. With more time and compute (0:40)
Two columns: more compute (all data with k-fold, seed and patch ensembles, 256³ at scale, encoder control, closing
the in-sample gap to M7 with longer 192³ training) and more time for the method (the offset, topology losses run
long, learned thickness, per-volume smoothing: on M7 probabilities the per-volume oracle is +0.012 above the best
single level). On relabelling (likely question): only targeted expert relabelling of the training data where model
and labels disagree, with validation and test labels left as released; here only the rule-based hole filling was feasible.

### 21. Credits (0:15)
Name the data, nnU-Net, the OpenMind encoder, the metric code, the 1st-place team (plug table, M7 only where used) and
the other write-ups.

## Likely questions

**Why nnU-Net, and not a transformer or another architecture?** The winning team used four nnU-Nets; nnU-Net
configures preprocessing, network and patch size from the data, and its ResEnc presets are strong 3-D
baselines. The budget allowed one long main run, so an architecture search would have been a gamble with no
control. Alternative: a transformer U-Net; listed as an option, not tested.

**Why a brain-MRI encoder for papyrus CT?** It is a public 3-D ResEnc-L encoder that loads directly into nnU-Net,
with a reported sample-efficiency gain, and sample efficiency mattered on a laptop GPU. Masked-autoencoder
pretraining mainly learns low-level 3-D structure (edges,
texture), the part most likely to transfer across modalities; that is an argument, not a measurement. A
random-initialisation control is the first next step.

**Why validate on only 22 volumes?** Because they come from scrolls that training never saw. A random split would
have given more volumes but would leak scroll texture into validation. Against the small size: paired per-volume
comparisons and a bar sized by measured seed noise.

**How do you know a gain is real?** Three identical runs give the noise: SE ≈ 0.0045 for a paired mean difference.
The bar for one run against one control is +0.0089, plus breadth and mechanism checks. The rules were written before
the results (timestamped decision log).

**Why 4,000 epochs, and why EMA?** The winners trained up to 4,000 epochs; on the A100 that took about 32 s per
epoch. The EMA chart shows the gain arrives late, in the learning-rate decay. EMA gave +0.041 at epoch 600 on the 4
check volumes and costs nothing at inference.

**Why 192³ and not 256³ directly?** Memory as first measured (20.9 GiB peak for a 256³ tile, a T4 has 16 GB). The
steady-state figure (8.7 GiB) and a completed hosted T4 run came later and showed that 256³ tiles fit a T4. A 256³
fine-tune (ft256b) was planned as a candidate as well, with 192³ inference tiles as the fallback (slide 8); no Colab
A100 or G4 session got through setup before its cut-off (4 Dec, 16:00 CET), so it did not run. After both private
scores the same recipe ran on the A100 from the final 128³ weights (ft256, 250 epochs in 7 h 15 min) as package 4
(slide 18).

**Why these post-processing steps, and why not tune thresholds harder?** Each step was kept only for a measured gain
on the official metric. Thresholds trade TopoScore against Surface Dice: 0.7 / 0.7 lost 0.0227.

**Did you copy the top entries?** Our weights are trained by us, with our own trainer, and selected only on our own
validation volumes; the schedule takes two credited elements from the 1st-place write-up (the 4,000-epoch budget and
250-epoch fine-tunes at larger patches), the post-processing contains their plug lookup table (credited), and other
ideas from the write-ups are credited on the slides where they are used. The M7 checkpoint is used as a reference and
for screening post-processing, never in any submitted package; the credited fusion with M7 was prepared and replayed
but not submitted. Package 1 is the result we claim.

**What is the alignment finding, and is it a bug?** Best shift (+1, +1, +1) on all 9 volumes of scroll 44430; on 4
training-scroll volumes our best shift is at most 2 voxels on one axis, and M7 is aligned everywhere through the same
code path. So it is not an inference offset; it is a generalisation or label-convention effect on unseen scrolls.

**Is inference reproducible?** The notebook pins wheels, checks its input by SHA-256, and the replayed packages
reproduce the cached validation scores within 0.0002 v15 (package 1; package 2 within 0.000003). GPU inference itself
is not bit-exact: two runs of package 1 from the same weights differ in 30 to 688 voxels per volume (of 16.8 or 32.8 million).

**Why not reinforcement learning, k-means, RANSAC?** Backup slide B2: each idea checked against what the metric needs.

**What would you do with one more week?** Slide 20; first the encoder control and k-fold training on all data.

**What do the deployed masks of the three packages look like?** Backup slide B3: packages 1, 2 and 4 on identical slices; every package on every volume is in the white paper's Appendix A.

## Placeholders

Fill these from the frozen runs (model freeze 5 Dec). Unless stated otherwise: official v15 scorer, the 22
validation volumes, the shipped post-processing, hole-filled validation labels ("closed"); raw labels where the key
says RAW. Paired comparisons report the mean gain and the number of volumes better.

| Key | Slide | Meaning and source |
|---|---|---|
| `FINAL_MODEL` | 5 | Shipped model in words (weights variant, patch size, mirroring, ensemble members). Final choice file of 5 Dec. |
| `FINAL_PP_CONFIG` | 5, 10 | Shipped post-processing, e.g. thresholds, majority passes, plug table, dust size. Closed-label tuning of the final candidate. |
| `RESERVE_AUDIT` | 4, 16 | One-time v15 on the 7 sealed volumes of scroll 44430, with the shipped package; or "not opened" with the reason. |
| `FINAL128_EMA_V15` | 7 | EMA weights at epoch 4,000, 22 volumes, 15 majority passes, raw labels (same protocol as the chart). A plain number: it is also drawn. |
| `FT256B_STATUS` | 8 | Outcome of the 256³ fine-tune (ft256b). Known: "Not run: no Colab A100 or G4 session got through setup before the pre-registered cut-off (4 Dec, 16:00 CET)." Decision log, 4 Dec 16:00. The fill adds that after both private scores the same recipe ran on the A100 as ft256 (package 4). |
| `FT192_GAIN` | 8 | Full 192³ fine-tune against the final 128³ weights: paired gain and volumes better, both post-processing settings. |
| `FT192C_RESULT` | 9 | 192³ fine-tune on hole-filled training labels against ft192: paired gain, volumes better, verdict of its rule. |
| `V15_128_CLOSED`, `V15_128_RAW` | 16 | 128³ choice alone (snapshot average, mirrored) with the shipped post-processing. |
| `V15_192_CLOSED`, `V15_192_RAW`, `BETTER_192` | 16 | 192³ choice alone (weight interpolation, mirrored); volumes better than the 128³ row. |
| `V15_ENS_CLOSED`, `V15_ENS_RAW`, `BETTER_ENS` | 16 | Their 0.5 / 0.5 ensemble = package 2; volumes better than the stronger single model. |
| `V15_P1_CLOSED`, `V15_P1_RAW`, `BETTER_P1` | 16 | Package 1 (192³ member retrained on 770 volumes); * in-sample; better = against package 2 on the 9 scroll-44430 volumes (†). |
| `V15_P4_CLOSED`, `V15_P4_RAW`, `BETTER_P4` | 16 | Package 4 (256³ fine-tune in place of the 192³ member, registered after both private scores); better = against package 2 (‡, a breakage screen). |
| `STAGE_NOTE` | 16 | Note under the table: what each "better" compares, the in-sample, † and ‡ marks, the post-processing used. |
| `FINAL_V15_CLOSED` | 16 | Package 2, which by the pre-registered rule is also package 1's validation figure. `FINAL_V15_RAW` stays in the values file but the deck does not use it (the raw figure is `V15_ENS_RAW`). |
| `FINAL_TOPO`, `FINAL_SDICE`, `FINAL_VOI` | 16 | Term means of the shipped package, 22 volumes, closed labels. |
| `FINAL_V15_53997`, `FINAL_TOPO_53997`, `FINAL_SDICE_53997`, `FINAL_VOI_53997` | 16 | The same on the 13 volumes of scroll 53997. |
| `FINAL_V15_44430`, `FINAL_TOPO_44430`, `FINAL_SDICE_44430`, `FINAL_VOI_44430` | 16 | The same on the 9 volumes of scroll 44430. |
| `M7_V15_CLOSED`, `M7_TOPO`, `M7_SDICE`, `M7_VOI` | 16 | M7 with the shipped post-processing (key `a14ee1086b6caec6`), same 22 volumes, hole-filled labels (in-sample for M7). |
| `RESULTS_SOURCE` | 16 | File or log the numbers on slide 16 come from. |
| `FIG_PANELS_FINAL` | 17 | Picture: package 1's deployed mask against M7 on the median unseen volume (`tools/render_review.py`, cut with `make_panel_figure.py`). |
| `PANEL_SCORES` | 17 | v15 of the volume shown and of the best and worst unseen volumes, with their ids. |
| `PANELS_SOURCE` | 17 | Run that produced the panels. |
| `KAGGLE_HEADLINE` | 1 (notes), 18 | One phrase, e.g. package 1's private score, worded as the claim sentence chosen in `docs/claims.md` (Section 4). |
| `CLAIM_SLIDE` | 18 | The claim sentence chosen in `docs/claims.md` (Section 4, with the Section 4.5 sentence for package 2), unchanged; the next item on the slide carries the Section 5 sentences. |
| `KAGGLE_TEAM` | 18 | Kaggle account the late submissions were made from. |
| `P1_DESC`, `P2_DESC` | 14, 18 | Contents of each package (models, weights, tiles, mirroring, post-processing). If package 2 fuses M7, say so and credit it here: "M7 checkpoint (1st-place team, Apache-2.0) at 0.7 + our model at 0.3, probability mean". |
| `P2_NOTE` | 18 | One or two sentences on what package 2 is and how it is reported: for an own-model variant, what differs from package 1; for the M7 fusion, "Package 2 is 70% M7, so it is reported as a credited ensemble, never as our model's score." 5 Dec decision. |
| `P2_WHY` | B1 | Why the second submission is what it is, one sentence (5 Dec decision). |
| `P1_RUNTIME`, `P2_RUNTIME` | 14, 18 | Hosted notebook run time on two T4s. |
| `P1_PUBLIC`, `P1_PRIVATE`, `P2_PUBLIC`, `P2_PRIVATE` | 18 | Kaggle public and private scores of the late submissions. |
| `P1_RANK_EQUIV` | 18 | Where package 1's private score would rank on the final private leaderboard. |
| `KAGGLE_SUBMISSIONS` | 18 | Submission ids or dates. |
| `P4_NOTE` | 18 | Package 4's outcome: its Kaggle result against package 2 and the headline, or that its score is pending (written by the package-4 fill). |
| `P4_DESC`, `P4_PUBLIC`, `P4_PRIVATE`, `P4_RUNTIME` | 18 | Package 4's row in the Kaggle table, added by the package-4 fill once Kaggle has returned its score. |
| `ALIGNMENT_FINAL` | 19 | Shift test repeated on the final model (scroll 44430 and the training-scroll volumes). |
| `FT192ALL_NOTE` | 19, B1 | Whether the fine-tune on all 770 volumes replaced ft192, and its check on the 9 scroll-44430 volumes. |
| `FIG_PACKAGES_COMPARE` | B3 | Picture: error maps of packages 1, 2 and 4 on identical slices (`tools/package_compare_figure.py`). |

## Sources

- White paper (`docs/whitepaper.md`): metric (Section 1), data, hole-filled labels and evaluation protocol (2), model,
  training, fine-tunes and tile memory (3), metric forensics, visual review and the displacement finding (4),
  post-processing (5), deployment (6), negative results (7), trade-offs and next steps (8), limitations (10). Check
  these numbers against the final white paper before the final build: the footers cite them.
- Decision log (`docs/decision_log.md`, a copy of the working log up to the cut-off named in its header, which lists
  how the copy differs), timestamped: seed noise and the shipping rule (3 Dec 16:05–17:20), fine-tune proxies
  (3 Dec 18:45, 20:35), hole-filled labels and ft192c (4 Dec 09:00), ft256b (09:15), package 2 fusion (09:55),
  ft192all (10:10), closed- and raw-label tuning, tile memory, package dry run (11:00–12:45), shift test (13:16),
  plane-fill rehearsal (15:00), replay of the frozen package 1 (5 Dec 09:18).
- 22-volume EMA scores: `logs/eval22.out`; tile memory: `logs/tile_cost.json` (work folder, not in this repository);
  hosted Kaggle T4 runs, 2–6 Dec.
- Label topology on slide 9: truth counts of the official scorer on raw and hole-filled validation labels (EMA
  epoch-2800 tuning caches).
- Competition: Kaggle discussions 671160 and 672634 (re-issued test labels), 7th-place write-up (topic 679251),
  final private leaderboard (1st place 0.62702).
