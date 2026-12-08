# Decision log

The pre-registered decision rules of this project and their results, in the order they were written (times are CET,
December 2026). Each rule was written before the result it governs; results were appended as they arrived. This copy
differs from the working log only in file locations (absolute paths of the private work folder are shown as `<work>/`,
paths on the training VM as `<vm>/`, paths on the project drive as `<project-drive>/`, and the VM address as `<vm-host>`),
in the wording of some entries, which state requests, approvals and proposals in plain words instead of quoting working
notes or naming who made them (no decision, condition, number, date or time is changed), and in one clause about the
wording of the documents, left out of the entry of 6 December, 09:29. Relative names such as `scratch/...`,
`colab/...`, `vm/...`, `logs/...`, `post/...` and `prob/...` also refer to the work folder; the scripts behind every
shipped result are under `as_run/` (see `as_run/README.md`).
This copy ends at the working log's entry of 7 December 2026, 18:01.

---

# Decision bar for the side experiments (written 3 Dec 16:05, before any of these results)

Default: the VM's 192^3 fine-tune keeps the plain trainer (nnUNetTrainerSheetSSL) and its recipe (LR 0.005, warm-up 10,
250 epochs, EMA 0.9998). The 128^3 anneal arms are a harm screen, not proof: they differ from the fine-tune in start
point (epoch 500 vs 4000), patch size, schedule and EMA, and single-seed noise is about as large as the effects sought.

## Trainer change (squeeze; gap and geometry heads are dropped)
A change goes into the fine-tune only if ALL hold:
1. Colab: squeeze vs control2 gains >= max(+0.005, 2*SE) v15 on BOTH post-processing configs (x15, x6);
   SE = SD of the per-volume differences laptop control vs control_b / sqrt(22) (pure seed noise, same protocol).
2. Replicate: a laptop squeeze run vs the mean of the laptop control and control_b clears the same bar.
3. At least 14 of 22 volumes better; gain still positive without the largest single change; positive on both scrolls
   (13 volumes of 53997, 9 of 44430).
4. Mechanism and no harm: VOI merge part and predicted tunnels down; Surface Dice not down by more than 0.005;
   validation pseudo-Dice during training not below the control (futility: stop an arm trailing by > 0.05 over epochs 2-10).
5. Implemented as an option inside nnUNetTrainerSheetSSL that is off unless an environment variable turns it on
   (class name, folders, transitions and Kaggle loader unchanged), and smoke-tested on the VM before 4 Dec 16:00.
No mid-run switch of the 128^3 main run: plausible effects (<= 0.005) do not justify the risk without a control.

## Fine-tune learning rate (Colab proxies from control2's weights, 40 epochs, warm-up 2)
ft192_lr5 and ft192_lr2 vs control2 (their start), same bar as above (Colab only, single seed):
- lr2 clears the bar against lr5 and lr5 does not clear it against control2 -> FT_LR 0.002 in start_ft.sh.
- otherwise keep 0.005. ft128_lr5 vs ft192_lr5 only informs the deck (patch-size effect).

## Reading the robust rule
compare_dirs / compare_variants accept on mean >= 0.001 AND (better >= worse OR without-largest >= 0.001): about a
30% false-accept rate per comparison with no real effect. An ACCEPT line alone is not a win.

## Observed seed noise (added 3 Dec 17:20, before any squeeze or fine-tune-proxy score)
Three plain controls of the identical recipe (x15): laptop control 0.4941, laptop control_b 0.4900, Colab control2
0.4900. Per-volume SD of paired seed differences 0.018-0.021; SE of a single-run paired difference ~0.0045. No platform
effect (control2 - control_b: mean -0.0000). Bars (x15): candidate vs 1 control 0.0089; vs mean of 2: 0.0077; vs mean
of 3: 0.0073. Primary test stays as registered (squeeze vs control2, same platform); vs the mean of all three controls
is reported as a secondary check only.

## Results (appended as they arrive)
- 3 Dec 18:45 ft192_lr5 vs control2: x15 +0.0127 (17/22, both scrolls, SD +0.011, merge and tunnels down) passes;
  x6 +0.0137 (16/22) passes every check except the mechanism (VOI merge +0.006). Strict verdict: does not clear the bar.
  FT_LR therefore moves to 0.002 only if ft192_lr2 clears the full bar against ft192_lr5 (it must be clearly better).
- 3 Dec 20:35 ft192_lr2 vs ft192_lr5: x15 -0.0108 (9/22 better), x6 -0.0129 (5/22), both scrolls negative, SD -0.019;
  fails every check -> FT_LR stays 0.005 (start_ft.sh default, unchanged). ft128_lr5 vs control2: +0.0032 / +0.0012
  (11/22, 9/22) -> the ft192_lr5 gain (+0.013) comes from the 192^3 patch, not from the extra LR cycle (deck).

## Second ensemble member: gate for the 192^3 fine-tune of the Colab branch (written 4 Dec 08:10, before any branch score)
Known at writing: VM EMA on all 22 volumes ep1500 x15 0.4976 / x6 0.5005, ep2800 x15 0.5040 / x6 0.5054. Candidate:
"branch192" = the VM fine-tune's recipe (start_ft.sh: raw final weights, 192^3, LR 0.005, warm-up 10, 250 epochs, EMA
0.9998) applied to the Colab branch's final weights; ~7.5 h and ~80 compute units on a Colab A100, under colab_resume.sh.
Start branch192 only if BOTH hold (scratch/ens_branch.sh prints the numbers):
1. branchema beats its own start (VM EMA ep1500) on both x15 and x6 (mean gain > 0);
2. the 0.5/0.5 probability mean of VM EMA ep2800 and branchema beats VM EMA ep2800 alone on both x15 and x6 (mean
   gain > 0), with at least 11 of 22 volumes better on x15.
Otherwise arm1 stops as planned and no further Colab credits are spent. Whether branch192 enters the Kaggle package is a
separate decision on the same 22 volumes against the VM's final choice (ensemble must beat the best single model).

## Hole-filled training labels: ft192c on Colab against the VM's ft192 (written 4 Dec 09:00, before any result)
Why: the hidden test labels were re-issued without the porous holes (Kaggle discussions 671160 and 672634); the training
labels were not. 7 of 12 sampled training labels carry such holes (2-55 tunnels each); the organizers' published fill
(3x3x3 binary closing, 1 iteration) removes almost all of them, adding 1.34% surface voxels over the training set. The
7th-place write-up (topic 679251) calls processing the training labels like the test labels its single most impactful
step. Our own masks show no pinhole tunnels after x15 + plug (a 3x3x3 closing changes nothing), so the gain may be small.
Candidate ft192c: the VM fine-tune's exact recipe (3d_fullres_192, batch 2, LR 0.005, warm-up 10, 250 epochs, EMA 0.9998,
from the same snapshots/final128.pth) trained on the hole-filled labels (data/closedseg701, pre-step pre_closed_labels.sh),
on a Colab A100 under colab_resume.sh. It takes the Colab slot planned for branch192 (correlated ensemble members add
about +0.001 per the forecast critique); the branch gate above still decides whether branchema joins an ensemble.
Evaluation: EMA weights of both runs, 22 validation volumes, configs m7_med15_lut_d2k and m7_med6_lut_d2k, scored against
the hole-filled validation labels (data/val_closed, primary: like the hidden test) and the raw labels.
ft192c replaces ft192 only if, on the hole-filled labels, its paired mean gain over ft192 is > +0.003 on both configs with
at least 13 of 22 volumes better, and it loses no more than 0.003 on the raw labels. Otherwise ft192 stays; ft192c may
still enter an ensemble under the ensemble rule (the ensemble must beat the best single model on the same volumes).

## 256^3 fine-tune of the Colab branch: ft256b (written 4 Dec 09:15, before any branch score)
Takes the place of branch192 above: the VM fine-tune's recipe (raw labels, 250 epochs, LR 0.005, warm-up 10, EMA
0.9998) at the winners' third patch size, 256^3 batch 1 (3d_fullres_256b1), started from branchema (the Colab branch's
final weights average) on a Colab A100 under colab_resume.sh (about 11 h, about 110 compute units). Why: the patch size
gave the only large fine-tune gain so far (192^3 proxy +0.0127 against +0.0032 at 128^3), the 1st-place ensemble
included a 256^3 fine-tune (weight 0.18), and the VM profile shows 256^3 batch 1 fits a 40 GB A100 (34.3 GiB without
compile). It starts as soon as branchema is pulled (about 12:00) and is stopped if condition 1 of the branch192 gate
fails (branchema must beat VM EMA ep1500 on both x15 and x6). Condition 2 is not required: ft256b is a patch-size
candidate, not only a diversity member. If Colab allows one GPU session at a time, ft256b runs first and ft192c after it
(ft192c result then about 09:00 on 5 Dec).
Use: EMA weights, 22 volumes, x15 and x6, raw and hole-filled labels. As a single model it replaces the VM's choice only
if it beats it by > +0.003 on both configurations with at least 13 of 22 volumes better; it enters an ensemble only under
the ensemble rule; every package must fit the Kaggle 9 h limit at its measured T4 cost (inference with 192^3 tiles is
allowed if 256^3 tiles do not fit a T4). Deck: the patch-size effect is read as (ft256b - branchema) against
(ft192 - final128).

## Post-processing target labels (written 4 Dec 09:20, before any closed-label tuning result)
The hidden test labels are hole-free (organizers' re-issue); our validation labels are not. The final package's
post-processing is therefore tuned with grid v5 against the hole-filled validation labels (data/val_closed: 3x3x3
closing of the surface class, ignore voxels kept), on the final candidate's probabilities. The raw-label tuning (the
VM's final_choice.json) is reported next to it. If the two choices differ, the closed-label choice ships, unless its
mean on the raw labels is more than 0.005 below the raw-label choice's (that would point to an artefact of our closing,
not to the test labels). First look: scratch/pp_closed.sh on VM EMA ep2800 (both label versions, before the final).

## Package 2 (own + M7, credited): fusion type and weight (written 4 Dec 09:55; own = VM EMA ep2800 in this test)
Fusion test on the 22 volumes (M7 trained on all of them, so M7 alone is best here: x15 0.6763, x6 0.6675):
M7 weight 0.7: probability mean 0.6704 / 0.6686, log-odds mean 0.6642 / 0.6650 (log-odds -0.0062 x15, 9 better / 13
worse; -0.0035 x6, 11 / 11). M7 weight 0.5: probability mean collapses to 0.5752 / 0.5648 (topo 0.25: where the models
disagree the fused value sits at the 0.5 seed threshold and sheets fragment), log-odds 0.6411 / 0.6422 (22 / 22 better).
Rule: package 2 fuses M7 at weight 0.7 with the final own model (or own ensemble, its internal weights kept) at 0.3, by
the probability mean; weights near 0.5 are not used with the probability mean. Its post-processing is tuned on the fused
validation probabilities against the hole-filled labels (in-sample for M7, so it will follow M7's preferences).
Own-only ensembles (models of one family that mostly agree) choose probability vs log-odds by the overnight comparison.

## ft192all: the chosen 192^3 fine-tune retrained on all 770 VM cases (written 4 Dec 10:10, before any result)
Why: the winner trained on all 786 volumes; we keep validation out of training. The VM has 770 cases preprocessed (757
training + the 13 validation CTs of scroll 53997); the 9 validation CTs of scroll 44430 and the 7 sealed ones are not
on the VM. ft192all = start_ft.sh's recipe unchanged (final128 init, 3d_fullres_192 b2, 250 epochs, LR 0.005, warm-up 10,
EMA 0.9998, save every 5, compile, 16 workers) on fold 2 (all 770). It starts on the VM when transition_ft.sh has
finished its GPU work (~03:00-05:00 on 5 Dec; not after 06:30), ends ~10:00-12:00, then predicts the 9 scroll-44430
CTs with the chosen 192^3 checkpoint variant, step and mirroring (vm/ft192all/start_ft192all.sh). Skipped if the VM's
final choice has no 192^3 member or chose ft192_avg.
Rule: in package 1 (and in package 2's own part) ft192all replaces the ft192 member (same variant, step, mirroring,
ensemble weight and post-processing) unless, on the 9 scroll-44430 CTs (unseen by both models), with the final
package's post-processing applied to each model's single-model probabilities and scored against the hole-filled labels,
its mean is more than 0.005 below ft192's for that configuration (a breakage guard: more data is the prior; 9 CTs cannot
resolve smaller differences). If ft192all is not ready by 13:00 on 5 Dec, ft192 ships. All validation numbers reported
for the package stay those of the ft192 version (out-of-sample on all 22 CTs); the substitution is reported separately.

## Amendment (4 Dec 10:20, before any closed-label result): closing steps in the closed-label tuning
The closed-label tuning of the final candidate uses grid v6 = v5 + per-sheet closing (close_r 1.75 = 3x3x3 cube; 3.25
plain and guarded), fill3d and plane fill, under the same robust rule; v5's own steps are unchanged. Measured cost on
one 320^3 volume (laptop CPU): base post-processing 10 s, closing +46-53 s, fill3d/plane fill +0-2 s. The Kaggle time
fit counts post-processing at twice the laptop time (slower notebook CPU); if the chosen configuration with closing does
not fit with the chosen models and mirroring, the closing step is dropped, not the mirroring.

## Results, 4 Dec 11:00-11:10
- Closed-label tuning, grid v5, VM EMA ep2800, 22 CTs (post/tune_ep2800_closed): best = start configuration t_high 0.5,
  t_low 0.3, majority x9, plug table, dust 2000, mean 0.5084; no toggle passes the robust rule (x6 -0.0009, x12 -0.0021,
  x15 -0.0022 with 10 better / 12 worse, dust 8k +0.0002, 20k -0.0001, t_low 0.4 +0.0000 (identical), median_k 13
  -0.0146). Raw-label run of the same grid started 10:55 (post/tune_ep2800_raw).
- Tile cost, laptop RTX 5090, one 320^3 CT, mirroring, step 0.5 (logs/tile_cost.json): 128^3 33.4 s / 1.7 GiB peak,
  192^3 46.1 s / 4.1 GiB, 256^3 33.4 s / 8.7 GiB (first call 20.9 GiB, cuDNN set-up). Scaled to the measured T4 costs
  (128^3 95 s, 192^3 158 s): a 256^3 model costs about 95-115 s per CT on a T4.
- Package-2 dry run (scratch/dry_p2.sh): staged archive (815 MiB, own EMA ep2800 0.3 + M7 0.7, probability mean) replayed
  offline on the laptop GPU; masks score 0.656149 / 0.700316 against the validation cache's 0.656148 / 0.700313 on
  3978531923 / 2544642863: the notebook reproduces the validated probabilities, fusion and post-processing.

## Results, 4 Dec 12:08-12:45 (branch end; recorded after the scores)
- Raw-label tuning (grid v5, VM EMA ep2800, 22 volumes): best 0.5062 = the same stage-1 config that won on the
  hole-filled labels (t_high 0.5, t_low 0.3, median x9 k14, LUT plug, dust 2000; closed 0.5084). Every step rejected.
  The two label versions choose the same post-processing, so the "closed vs raw" rule has nothing to arbitrate here.
- Colab branch (22 volumes): raw weights x15 0.5034 / x6 0.5039; branchema x15 0.5015 / x6 0.5071.
- Gate condition 1 (branchema vs its start VM EMA ep1500): x15 +0.0039 (12/10), x6 +0.0066 (12/10) -> PASS:
  ft256b continues (it does not need condition 2).
- Condition 2 (0.5/0.5 prob mean VM EMA ep2800 + branchema vs VM EMA ep2800): x15 +0.0020 (12/10), x6 +0.0007
  (11/11; compare_dirs' robust rule says REJECT). The written condition (mean gain > 0 on both, >= 11/22 on x15) holds,
  but the margin is small; whether branchema joins the final ensemble is decided on 5 Dec against the VM's final choice.
- Colab arm1 stopped 12:25; balance 385.96 CU (arm1 ~138 CU since 21:55 3 Dec). ft256b: A100 "Service Unavailable"
  at 12:29 (capacity); colab_resume.sh retries every 15 min, 12 attempts.
- Hosted T4 test (kernel version 2, stage-t4-256-p2-1204: own EMA ep2800 relabelled 3d_fullres_256b1 at 0.3 + M7 at 0.7,
  probability mean, mirroring, step 0.5): queued ~75 min, then COMPLETE: "2 GPU(s); 2 shard(s); 535 min left",
  "shard 0: 1407735 242.8s mirror=True", valid one-mask submission.zip, no OOM with 256^3 tiles on a T4. 120 CTs on
  2 T4s at this cost: ~4.05 h (first CT includes warm-up). Output: <work>/kaggle/hosted-out-t4-256-p2.
  Kaggle GPU quota (SDK, 11:40): 30 h/week (timedelta 1 day 6 h), 7 min used, refresh 5 Dec 00:00 UTC.
- Displacement check (4 Dec 13:16; audit finding: own masks sit 1-4 voxels off the labels on the held-out scrolls, best
  shift (+1,+1,+1) on all 9 scroll-44430 CTs, M7 aligned on 22/22). In-sample test on 4 training-scroll CTs (one per big
  scroll; both models trained on them; same sheet_predict path; interior voxel Dice at p>=0.5, 39 shifts):
  own EMA ep2800 D0 0.377/0.583/0.789/0.466, best shifts (0,0,-2) +0.029, (0,1,0) +0.001, (0,0,0), (0,0,1) +0.003;
  M7 D0 0.766/0.769/0.905/0.699, aligned on all 4. -> No global inference offset (same code path for both models;
  in-sample mostly aligned). The held-out offset is a generalisation/label-convention effect on unseen scrolls, not a
  fixable pipeline bug. Second finding: in-sample our fit is far below M7's (voxel Dice 0.38-0.79 vs 0.70-0.91).
  Files: <work>/scratch/insample/ (out.txt, own/, m7/).

## Closed-label grid v6 rehearsal result and a plane-fill amendment (written 4 Dec 15:00, before the final candidate's v6 run)
Rehearsal (VM EMA ep2800, 22 CTs, hole-filled labels; post/tune_ep2800_closed_v6): the robust rule accepted plane_fill
(0.5084 -> 0.5138, +0.0053, better 12 / worse 6), but the gain is ONE volume: 1642047701 +0.1183 (topo +0.394: a filled
hole removes a tunnel); 18 volumes change by < 0.001; losses -0.0010 (1108059824) and -0.0012 (489804959); mean without
the largest -0.0001. Closing (close_r 1.75 / 3.25 / guarded), fill3d, t_high 0.4, plug6 and dust variants were rejected.
Reading: a rare, large topology repair with a tiny downside; plausible on the hidden test (hole-free labels), but a
single-volume acceptance is exactly the false-accept pattern of the robust rule.
Amendment for the final candidate's grid v6 (scratch/p1_early.sh output), fixed now: plane_fill ships only if (a) grid v6
accepts it on the final probabilities, (b) no volume loses more than 0.003 with it, and (c) its measured per-CT time on the
laptop, doubled for the T4, still fits the Kaggle budget with the chosen models. If it is accepted on one volume only,
the paper reports it as such (with the per-volume table), not as a general gain.
- Plane-fill cost (4 Dec 15:05, laptop CPU, 320^3 CT 1642047701, x9 config): 7.6/8.1 s without, 9.7/9.9 s with plane_fill
  (+~2 s; ~+4 s on Kaggle's CPU) -> condition (c) holds for any package (budget ~500 s per CT).
- Replay check (4 Dec 15:20): tools/replay_match.py replaces dry_p2's parser (it searched the evaluator's JSON output file
  as if it were a folder, hence "CHECK"). Re-run on the 4 Dec package-2 dry replay: masks vs the post-processed stored
  probabilities differ in 1.9e-5 / 5.1e-5 of voxels (Dice 0.99988 / 0.99984), scores within 3.2e-6 -> REPLAY MATCH.
  Negative control (wrong config m7_d6): Dice 0.960 / 0.969 -> MISMATCH. build_from_choice.sh fails on a mismatch.

## ft256b dropped (4 Dec 16:00, pre-registered cut-off in scratch/dec5_plan.md)
Colab refused A100 and G4 on 10 attempts from 12:29 to 15:59 (one A100 at 13:03 lost its connection in setup). The cut-off
stopped the supervisor at 16:00 (colab/ft256b_cutoff.sh), so the slot stays free for ft192c (start_ft192c.sh, from ~18:30,
no start after 03:30). Saturday step 1 therefore compares the VM choice with ft192c only; overnight_eval's ft256b steps
(a1, c) stay idle. Considered and not run: a fusion of VM ft192_ema with p22_colab_branchema in place of ft256bema (prior
evidence +0.0020 x15 ACCEPT / +0.0007 x6 REJECT for VM ep2800 + branchema: below the bar, and it costs Kaggle time).

## Report-only organizer data staged (4 Dec 16:20) — sealed until after the freeze
106 labelled volumes sample_00807-00916 (public bucket hf://buckets/scrollprize/datasets/surfaces/kaggle; 320^3 uint8
images, labels 0/1/2 like the training labels) are downloading to the VM: <vm>/data/organizer106_reportonly
(README inside; script tools_o106/o106_get.sh; log logs/organizer106_get.log). No script reads this folder before the
freeze (Sat 5 Dec 13:00). After the freeze it is scored ONCE for the frozen packages and M7, and reported as an external
check, never used to choose, tune or swap anything (a disappointing result changes nothing that was submitted).
- Download complete 16:37: 106 images + 106 labels, 3.4 GB (sample_00825/00849/00855/00876 do not exist: HTTP 404).
  sha256sums.txt (212 lines) in the folder; its own SHA-256 starts 8e25400e8d4e0308.

## VM test kit smoke test (4 Dec 17:11, before the final choice)
final-repo copied to <vm> final-test/ (never the live code folder). scripts/check_env.sh: 24 ok, 3 expected warnings
(GPU busy, no weights checksums, no final choice), 0 failures; all 82 inference and 23 scorer pins match. scripts/test_model.sh
with a test choice (VM EMA epoch 2800 snapshot, no mirroring, frozen default post-processing) on CT 1642047701: total
167 s (inference 35 s beside the running training job, scoring 114 s); raw v15 0.730015 against the laptop cache
0.730016 (same weights and post-processing); hole-filled 0.730141; panels rendered. Training was unaffected (8.7 of 80 GB).

## ft192 timing measured (4 Dec 18:25) and its consequences
ft192 started 18:13 CET (3d_fullres_192, batch 2, init final128 epoch 4000, LR 0.005, warm-up 10, compile; 27.8 GB, 100% GPU).
Epoch times 159.2 s (first, compile), 132.6, 134.0, 129.0 s -> ~133.5 s per epoch with overhead, not the assumed 88-101 s
(linear scaling from 30.5 s at 128^3 would give ~103 s). 250 epochs -> training ends ~03:30-03:45 CET Sat (eval_loop2 shares the
GPU every 25 epochs). Consequences: transition_ft's "final inference choice" ~05:00-06:30 CET; p1_early's closed-label grid
~07:30-08:30; ft192all (same 133 s/epoch, 250 epochs = ~9.2 h) cannot finish before the 13:00 freeze -> it cannot be in package 1;
it is the natural package-2 candidate (own-model variant) if it starts before its 06:30 UTC deadline and passes the pre-registered
ft192all rule (ships unless > 0.005 below ft192 on the 9 scroll-44430 CTs, hole-filled labels). ft192c on Colab (~9-10 h) must
start by ~01:30 CET to report before the 12:00 overnight-eval deadline. No epochs are cut anywhere (standing rule).

## Saturday rules after the readiness review (written 4 Dec 19:02, before any ft192, ft192c or closed-label result)
Measured timing: ft192 ~133 s/epoch -> ends ~03:30-03:45; transition_ft's final inference choice ~05:00-06:30. p1_early's
grid v6 starts from an empty cache: 1.9 h (no toggle accepted), 3.5 h (one, as in the rehearsal), 4.4-5.2 h (two) -> P1's
closed-label config ~07:30-11:30. ft192c got a Colab A100 at 18:40 (setup ~30 min, 250 epochs at ~101 s = ~7 h) -> its EMA
predictions ~03:00-04:30 if the session survives.
1. Package 1 (P1) = transition_ft's final inference choice with p1_early's closed-label grid-v6 config, merged by
   scratch/make_p1_choice.py, if (a) plane-fill amendment (b) holds (p1_early runs scratch/plane_fill_check.py; else
   --plane-fill-off) and (b) the closed config's mean on the RAW labels (p1_early's score_fixed on val_all) is not more than
   0.005 below the VM's raw-label grid-v5 mean for the same base ("TUNED <base>" line). Otherwise the VM's raw-label config
   ships (build with ALLOW_UNMERGED=1, logged).
2. Late winners. ft192c replaces the ft192 member of P1 only if it passes its A/B (hole-filled labels > +0.003 with both
   fixed configs, >= 13/22 volumes, raw-label loss <= 0.003) AND its own grid v6 can start by 09:00 (so it ends by ~12:30).
   If it passes later: scored with P1's tuned closed config (score_fixed, hole-filled labels), it replaces the member only if
   its mean under that config is at least the base's mean under the same config (the config was tuned on the base, so this
   favours the base); otherwise it is a package-2 candidate. The same timing rule applies to any ensemble with a Colab member.
3. Own ensembles fuse probabilities (mean), as transition_ft builds them. The overnight log-odds vs probability comparison
   cannot run (it needed ft256b), so no log-odds variant is considered.
4. ft192all cannot be ready for P1 (250 epochs x ~133 s = ~9.3 h); rule "if ft192all is not ready by 13:00, ft192 ships"
   applies. It still starts if the choice line arrives before its 06:30 UTC (07:30 CET) deadline, as a package-2 candidate.
   To stop it: kill start_ft192all.sh first (it resumes the trainer with --c), then the fold-2 trainer.
5. Package 2 (P2), default unless withdrawn by 14:00: an own-model package whose weights differ from P1's, ready
   (choice file + REPLAY MATCH) by 18:00. Order, to hedge the label convention (one package with a hole-filled-label model,
   one without, when possible):
   - if P1 contains ft192c: ft192all in place of the ft192 member (P2-a, below) if ready, else the VM's own choice with
     its p1_early closed config;
   - if P1 does not contain ft192c: P1 with ft192c in place of the ft192 member if ft192c passed its A/B (P1's config, or
     ft192c's own grid v6 if done by 16:00); else P2-a if ready; else the runner-up of transition_ft's accepted candidates
     with P1's config.
   P2-a = ft192all in place of P1's 3d_fullres_192 member with P1's post-processing, if start_ft192all.sh logs END by 16:30
   and its rule holds (not > 0.005 below ft192 on the 9 scroll-44430 CTs, hole-filled labels, P1's config). Its replay uses
   scroll-44430 CTs (make_p1_choice.py --replay-ids 2770853879 2544642863; ft192all trained on the scroll-53997 CTs).
6. Timing of the submissions: P1 is built and published as soon as no pending input can change it under rules 1-2, also
   before 13:00, and submitted once its notebook version is COMPLETE and its output is checked; 13:00 stays the latest P1
   decision. Each final package gets fresh slugs (SUFFIX p1f / p2f), so each submitted notebook has exactly one version.
7. Kaggle time: the mirroring guard's real limit is ~470-480 s per CT (60-61 CTs per shard), not ~500 s; a package must
   measure <= ~420 s per CT with post-processing time doubled for the T4 CPU.
- Evening fixes (4 Dec 18:58-19:07, from the readiness review; operational, no rule changed): pull_vm_prob.sh made
  collision-safe (flock per folder, PID temp names, atomic mv); overnight_eval.sh pulls only ft192_ema (no other comparison
  uses ft192_final/final128/ema128 since ft256b was dropped); p1_early.sh retries its pull for 1 h and adds the raw-label
  score and plane-fill check; build_from_choice.sh requires a merged choice (make_p1_choice.py), loads the post-processing
  strictly, verifies cached checkpoints by SHA-256, takes the replay CTs from the choice ("replay_ids") and fails without the
  mask check; stage_private_sheet.py rejects unknown post-processing keys; session_from_drive.sh bounds the restore
  (timeout 5400, colab-sh -t 1800). Dry build of a merged test choice (VM EMA ep2800 + its closed v6 config): 255 s, VM replay
  54 s, REPLAY MATCH (Dice 0.99990 / 0.99982), shipped config printed.
- ft192c attempt 2 (fc1t2, A100 granted 18:40): the session vanished during the data restore; the pre-fix script waited in
  colab-sh -t 0 until it was stopped at 19:05 (the hang the review predicted); attempt 3 uses the bounded restore.

## Correction to the 19:02 rules (written 4 Dec 19:24, before any ft192, ft192all or ft192c result)
The 133 s/epoch premise was wrong: those epochs overlapped transition_vm's mirrored predictions on the same GPU. Clean
ft192 epochs take 93.8 s (epochs 9-29); eval_loop2's pauses every 25 epochs add ~15 s/epoch on average (~109 s). At epoch
31 (19:18): ft192 ends ~02:00 CET (validation ~02:10); final inference choice ~03:40-04:50; ft192all (run_all.sh, no eval
loop, ~94 s/epoch) ends ~10:15-11:30, predicts its 9 CTs, and the compare verdict comes ~11:00-12:30. Therefore:
- Rule 4 is withdrawn: the 10:10 ft192all rule applies to package 1 unchanged (ft192all replaces the ft192 member if ready
  by 13:00 and not more than 0.005 below ft192 on the 9 scroll-44430 CTs). If ft192c entered P1 under rule 2, the swap does
  not apply to P1 (ft192 is no longer in it) and ft192all goes to package 2.
- Rule 6: the ft192 version of P1 (package A) is still built and published as soon as its choice is final (SUFFIX p1f).
  If the ft192all rule swaps by 13:00, the swapped package B (make_p1_choice.py --swap-192-dir ... --candidate
  ft192all_<v>_rp --replay-ids 2770853879 2544642863; SUFFIX p1all) is built and submitted as P1; otherwise A is P1.
- Rule 5 gets a first branch: if P1 = B, then P2 = A (already built; it differs in the 192^3 weights), unless ft192c passed
  its A/B and is not in P1, in which case P2 = A with ft192c in place of the ft192 member. Otherwise rule 5 as written.
- Replay path for a package trained on the scroll-53997 CTs (4 Dec 19:36): make_p1_choice.py --replay-ids 2770853879
  2544642863 + build_from_choice.sh replays two scroll-44430 CTs (320^3 + 256^3): 251 s, REPLAY MATCH (Dice 0.99986 /
  0.99990); 2544642863 scores 0.494729 as in the first dry build (same model and config), so the replay is reproducible.

## Clarifications to the Saturday rules (written 4 Dec 20:20, before any ft192, ft192all, ft192c or closed-label result)
From the independent review of the evening fixes (gaps in rules 2, 5, 6 and the 19:24 correction). A point that changes a
rule replaces that part of it; everything else stands.
1. ft192c and P1 (replaces both branches of rule 2). ft192c can change P1 only if (a) its EMA predictions are on the laptop
   by Sat 08:00, (b) it passes rule 2's A/B, and (c) by 12:00 the swapped package (ft192c in place of the 192^3 member,
   predicted on the 22 CTs with P1's mirroring and step and fused like P1, 128^3 member first) scores at least P1's
   candidate under P1's post-processing on the hole-filled labels (the config was tuned on the base, so this favours the
   base). No own grid for P1. Otherwise ft192c is a package-2 candidate only (rule 5), with P1's post-processing.
2. "The ft192all rule swaps by 13:00" means ft192all_compare.sh's verdict line exists by 13:00 and says swap. If B then has
   no REPLAY MATCH by 14:00, A is P1 and B is the P2-a candidate.
3. Submission of package A (rule 6 and the correction): A is built and published as soon as its choice is final, but
   submitted only when P1 is settled: the ft192all verdict is in (or 13:00 passed without one), and ft192c is settled
   (08:00 passed without its predictions, its A/B or check (c) failed, or it entered P1). Then the P1 package (A, B or the
   ft192c variant) is submitted; P2 follows rule 5. Both submissions stay available for the registered branches.
4. Swapped packages (B, P2-a, every ft192c variant) ship exactly the post-processing A shipped (kaggle/post-<A label>.json),
   including --plane-fill-off or the VM raw config if A used them; ft192all_compare.sh scores with that file; a swapped
   build's shipped key must equal A's.
5. Replay candidates: no separate _rp prediction. For a single-model P1, the candidate of B or P2-a is the 9-CT folder that
   start_ft192all.sh names in its "END predicted the 9 scroll-44430 CTs" line (act on that line, not on "END ft192all
   exit=0"); for an ensemble P1, the VM fusion (0.5/0.5, 128^3 member first) of the 128^3 member's folder and that folder,
   pulled before the build. This replaces "--candidate ft192all_<v>_rp" in the correction.
6. score.lock order, applied by hand (flock has no priority; laptop GPU predictions also take the lock): p1_early's grid >
   ft192all_compare.sh > the A/B scoring (score4.sh) > ft192c predictions for check (c) > any other tuning. Never two grids
   at once. p1_early's grid is not paused; a lower-ranked job is paused only when a higher-ranked one is due.
7. Rule 5's "runner-up", defined: if P1's base is a single 192^3 model, transition_ft's 128+192 probability-mean ensemble;
   if P1 is that ensemble, its single 192^3 base; after a rollback to 128^3, transition_ft's pre-rollback 192^3 base. Always
   with A's post-processing; its 22-CT folder is pulled (pull_vm_prob.sh) before the build. If no P2 candidate has REPLAY
   MATCH by 18:00, the first one to get it is submitted before Sun 06:00; otherwise there is no P2.
8. Kaggle time before every build (rule 7): T4 inference from transition_ft's table plus twice the laptop post-processing
   time must be <= 420 s per CT; if not, first drop the closing steps (close_r 0, close_guard off; 10:20 amendment), then use
   step 0.5 instead of 0.33; the change is recorded in the choice's provenance.
9. No ft192 choice by 06:00: the 128^3 fallback's grid starts by hand. A ft192 choice that arrives by 07:00 replaces the
   fallback (its grid is stopped; p1_early proceeds); after 07:00 the fallback is P1 for good, p1_early.sh is stopped, and
   the ft192 choice is a package-2 candidate (rule 5's runner-up slot). ft192all still starts if the choice comes before its
   07:30 deadline (P2-a).
10. The own + M7 alternative no longer "must start by 13:00": on an objection by 14:00 its build starts at once (20-40 min)
   and it is P2 by ~18:00.
11. A re-push of a final package uses a fresh suffix (p1f2, p1all2, p2f2); the submit command uses the version that
   kernels push or kernels status reports, never an assumed version 1.
12. If overnight_eval logs "FAIL pull ft192_ema (try 3 of 3)", the A/B's ft192 side is pulled and scored by hand
   (pull_vm_prob.sh, score4.sh, compare_dirs) before any ft192c decision.
- Operational (same time): Colab sessions are reclaimed ~21 min after the last client traffic, busy kernel or not (fb1t3,
  fc1t2, fc1t4; confirmed from the CLI's connection log); restore_data.sh now prints a heartbeat every 20 s and the restore
  gives up after 10 min without news. score4.sh holds score.lock for all its runs; the laptop replay in
  build_from_choice.sh waits at most 15 min for the lock and says who holds it.

## New post-processing candidates tested tonight (written 4 Dec 20:46, before any of their results)
Our weakest metric component is TopoScore (0.17-0.23 against surface Dice ~0.75 and VOI ~0.54 on the 22 CTs), and the
top teams' gaps came mostly from topology post-processing. Candidates (e.g. hole filling by sheet interpolation, tunnel
filling, bridge splitting, the runner-up's published global interpolation applied to OUR masks) are tested tonight on the
22 validation CTs with the 128^3 fallback base's probabilities (vm_avg5_128_tta, mirrored) as the development proxy,
hole-filled labels first. A candidate becomes a toggle in P1's grid (a "v7" grid for p1_early, restarted while it still
waits) only if, by 02:30: it passes the robust paired rule on that proxy (mean > +0.003, >= 13/22 better, gain without
the largest single gain > 0), does not lose more than 0.003 on the raw labels, holds the sign on a second proxy (VM EMA
ep2800), and costs <= 60 s per CT on a T4 (2x the laptop time); and the grid can still start by ~05:00 and end by
~10:00. Otherwise it is reported only. P1's final post-processing is still decided by p1_early's grid on the final base
(robust rule), so a toggle that does not help the final base is not shipped. No other team's weights are used.

## Test-time augmentation variants on the laptop GPU (written 4 Dec 20:49, before any of their results)
The laptop GPU predicts the 22 validation CTs with the 128^3 fallback model (avg5_128) using (a) mirroring plus one 90-degree
rotation about the volume's first axis (2x the mirrored cost) and (b) an equal-cost set (4 rotations x 2 flips = 8 passes,
the same cost as mirroring). A variant is considered for P1 only if, scored with the same post-processing as the mirrored
baseline (vm_avg5_128_tta), it passes the robust paired rule on the hole-filled labels (mean > +0.003, >= 13/22, gain without
the largest > 0) with raw-label loss <= 0.003; the final package still fits rule 7 (<= 420 s per CT on a T4); and it is
implemented in the shipped inference with REPLAY MATCH by 12:00. Otherwise it is reported only. Laptop GPU predictions take
logs/score.lock (RAM) and end by 02:15. Training on the laptop GPU was considered and rejected: a 192^3 fine-tune would take
~14-21 h there (~3x the A100's 96 s/epoch) and would compete for RAM with P1's tuning from ~04:00.

## Results, 4 Dec evening (recorded as they arrive)
- 21:14: the VM's 128^3 fallback base avg5_128_tta (mirrored) with its grid-v5 post-processing tuned on the RAW labels: mean v15
  0.5299 on the 22 CTs (median x9 k14, LUT plug, dust 2000; full JSON in <vm>/logs/compare128). Untuned x15 references from
  transition_vm: final128 0.5041, final128 mirrored 0.5212.
- ft192 quick checks (4 val CTs, EMA weights, x15): ep25 0.5787, ep50 0.5845, ep75 0.5793; the 128^3 run's EMA on the same CTs:
  ep3800 0.5903, ep3900 0.5812.
- Colab ft192c: attempts 5-7 refused for capacity (A100 and G4), 20:23-21:14.
- Operational definitions (22:13, before any governed result): package C = P1 with ft192c in place of the 192^3 member
  (clarification 1); as P1 it uses SUFFIX p1c (re-push p1c2); as P2 (rule 5) it uses p2f. Registered suffixes: p1f, p1all,
  p1c, p2f, m7 and the re-push forms p1f2, p1all2, p1c2, p2f2. Clarification 4's equal-key condition applies to B, P2-a and
  C (same model structure as A) and is enforced; rule 5's runner-up (a different structure) uses A's post-processing except
  where clarification 8's time fallback requires --closing-off (recorded in provenance). After a rollback to 128^3, B, C and
  P2-a do not exist and P2 is the runner-up of clarification 7. The own + M7 alternative (clarification 10) uses A's
  post-processing (no fused re-tuning: no time); its T4 time is known from the 4 Dec hosted test (own 0.3 + M7 0.7, mirroring,
  step 0.5: 242.8 s per CT including warm-up).
- 22:27: ft192c started on Colab (attempt 9, fc1t9, A100 granted 21:51), the first session to survive the restore since the
  heartbeat fix (restore 22:25, MD5 and file list verified; 770 hole-filled training labels built on the VM). Same recipe as
  ft192 (lr 0.005, warm-up 10, 250 epochs, EMA 0.9998, init final128). At ~101 s/epoch it ends ~05:30; its EMA predictions
  should reach the laptop ~06:30-07:00, inside clarification 1's 08:00 limit.
- 22:40 operational: the 22:27 ft192c start failed after 20 s, before epoch 0. nnU-Net refused the preprocessed folder because
  it held two file endings: the pre-step's marker file .closed_labels sat inside the data folder (its "ending" counts as a
  second data format). Fixed in colab/xfer/pre_closed_labels.sh (backup .bak_1204j): the marker lives in /content/snap,
  and the pre-step now runs nnU-Net's own format check, so such a fault fails the pre-step, not the training. Restarted on the
  same session (no new restore): the failed attempt's logs archived on the VM as fail1_*, marker moved, checkpoint puller and
  Drive migration (deadline Sat 10:40) restarted. Training started at 22:37 (epoch 0, warm-up learning rate). Same recipe;
  the end moves from ~05:30 to ~05:40.
- 23:38 clarification (before the post-processing sweep reported any verdict): where a rule says "gain without
  the largest single gain" (the 20:46 rule), the paired mean is recomputed after dropping the volume with the largest POSITIVE
  change, as written. compare_dirs' "without largest" drops the largest absolute change, which is more lenient whenever that
  change is a loss; it is reported but is not the registered quantity. Rules worded "without the largest single change"
  (3 Dec trainer rule) drop the largest absolute change, as written. The ft192c A/B rule has no such condition. p1_early's
  grid keeps its registered selection (tune_postprocess.robust_accept), unchanged.
- 23:38 result, TTA variants (20:49 rule), laptop GPU, 22 CTs, hole-filled labels, v6 config, 128^3 fallback avg5_128:
  (a) mirror + rot90: -0.0129 paired (11/22 better; without the largest single gain -0.0144); (b) 4 rotations x 2 flips
  (Z flip): -0.0137 (10/22; -0.0152). Laptop control (mirroring only, recomputed): -0.00001, largest single change -0.0002.
  Both fail every condition; raw labels not scored (not reached). Mechanism: rotated passes give lower foreground logits
  (masks ~5-6% smaller), sheets break apart under the fixed post-processing (e.g. 3090197578 TopoScore 0.909 -> 0.22).
  The model is not invariant to 90-degree rotations about the first axis. P1 keeps plain mirroring. Report only.
- 5 Dec 00:07 results, post-processing candidates (20:46 rule), proxy 1 = vm_avg5_128_tta, base v6 config 0.5300 (hole-filled labels):
  E1a larger height-map hole fill (plane_tile 128, plane_max_hole 4000): +0.0047, 13/22 better (two of them +3e-7 and +4e-7),
  without the largest single gain +0.0002; raw labels +0.0050 (14/22); proxy 2 (VM EMA ep2800) -0.0002 (11/22) -> FAILS the
  sign condition, and amendment (b) on proxy 2 (948300397 -0.0064). E1b (96/1600): +0.0001, 8/22 -> fail. E2 hole fill with a
  local Betti check: G1 +0.0047 but 4/22 better, G2 +0.0046 7/22, G3 +0.0001 2/22 -> fail on the count (structural: predicted
  tunnels match none of the label's on 20 of 22 CTs; the tunnel term moves only on the 6 tunnel-free labels). E3 trimming
  low-probability flanks: C1 -0.0008 (14/22); C2 +0.0022 is a metric artefact (its three largest gains are spurious cavities on
  cavity-free labels, which switch on the cavity term); corrected about -0.0010 (9/22) -> fail. No candidate passes: no v7 grid,
  p1_early stays armed with grid v6, nothing in the shipped code changes. Report only.
- Diagnosis for the paper (same run): 95% of unmatched predicted components (4029 of 4222) are slivers that exist only after
  the scorer blanks the unlabelled class: the low-probability outer layer of predicted sheets (3-5 voxels thick vs ~1.8 in the
  labels) sticking out by one voxel. VOI loss: 95% voxel-level (false-positive voxels 1.60 bits, missed 1.00), 5% splits and
  merges. Surface Dice loss: 75% from offsets of 2-8 voxels. Simple label-free thinning loses (it fragments sheets). Caveat: the
  3x3x3 closing of the hole-filled labels adds label tunnels on 8 of 22 CTs (merges neighbouring sheets), which biases
  topology-targeted tuning on val_closed.
- 5 Dec 00:10 operational: the watcher's kernel-tail client for fc1t9 (colab exec, started 23:30) hung for ~40 min after its cell had ended (server: kernel idle twice); it blocked new tails (no GPU readings for the guard; the 30-min arm-log line kept it 'busy'). Killed that client by PID (local only; training is detached on the VM and was unaffected: epoch 50 at 00:07, 100.8 s/epoch).
- 5 Dec 01:03 operational definitions (round-4 review; before any governed result):
  (a) Clarification 9's fallback (P1 = the 128^3 model alone): P2-a is the late VM choice with ft192all in its 192^3 slot, at
      that choice's own step and mirroring (10:10 ft192all rule), shipping A's post-processing (equal key, enforced). The
      choice tool compares step and mirroring with A only when A has the 192^3 slot being swapped (B, C, P2-a on A's models);
      fixed in scratch/make_p1_choice.py (backup .bak_1204l), 83/83 tests pass, the old tool fails the fallback case.
  (b) Package A is the reference: when A itself needs clarification 8's time fallback (--closing-off), its key changes and
      that change is recorded with --allow-key-change; B, C and P2-a then take A's new key. --allow-key-change stays refused
      for any swap (B, C, P2-a) and for --plane-fill-off.
  (c) Colab ft192c end, measured wall-clock rate (~104 s/epoch with validation and checkpoints): ~05:50-06:00; raw and EMA
      predictions ~30-45 min; laptop copy and A/B scoring ~06:45-07:30. Clarification 1's 08:00 limit holds, with less slack.
- 5 Dec 02:25 results, VM model selection (transition_ft, 22 validation CTs, raw labels, fixed comparator config majority x15 +
  plug table + final dust; ft192 ended 01:12): ft192_final 0.5087 (baseline); ft192_best 0.5038; ft192_ema 0.5113 (+0.0026,
  16/22); ft192_avg (ep175-225 + final) 0.5137 (+0.0049, 15/22); wise50 0.5161 (+0.0074, 16/22); final128 0.5041. Chosen single
  model: wise50 with mirroring (wise50_tta); step 0.33 adds nothing (-0.0001). 128^3 + 192^3 ensemble ens_tta (avg5_128 +
  wise50, mirroring, step 0.5) 0.5299: +0.0131 over wise50_tta (16/22); the 128^3 fallback avg5_128_tta 0.5282 (-0.0017 vs
  ens_tta, 8/22). Final inference choice 02:23: ens_tta; the VM tunes its raw-label grid v5 on it; ft192all started 02:23
  (wise50's recipe on all 770 cases, ends ~09:00). p1_early saw the choice 02:24:53 (grid v6, hole-filled labels).
  Laptop check of vm_ft192_ema (ft192c's A/B baseline): x15 raw 0.5113 (= the VM's), x15 closed 0.5126, x6 raw 0.5145,
  x6 closed 0.5163.
- 5 Dec 03:19 result: the VM's raw-label grid v5 on ens_tta: mean 0.5308 (22 CTs; the untuned comparator config gave 0.5299), no closing (close_r 0.0), median x9, plug table, dust 2000. This is rule 1 b's comparator for P1's closed config (ship the closed config unless it loses more than 0.005 on the raw labels, i.e. below 0.5258).
- 5 Dec 03:42 operational definition (before any ft192c result): package C's 192^3 member is ft192c in the SAME VARIANT as P1's
  192^3 member (the principle of the 10:10 ft192all rule, which start_ft192all.sh applies to B). P1 = ens_tta, whose member is
  wise50 = average_checkpoints(final128.pth, checkpoint_final.pth of the fine-tune), so C's member is wise50 of ft192c =
  average_checkpoints(final128.pth, ft192c's checkpoint_final.pth), in that order, exactly as transition_ft.sh and
  start_ft192all.sh compute it (the laptop's runs/vm-final128/final128.pth is byte-identical to the VM snapshot: sha256
  56f1caa2..., 820477861 bytes). Gate (b) stays as registered: the A/B of the EMA weights of both runs. Check (c): the 22 CTs
  predicted with wise50 of ft192c at P1's mirroring and step (mirrored, 0.5), fused 0.5/0.5 with vm_avg5_128_tta first, scored
  under A's post-processing on the hole-filled labels, must score at least P1's candidate vm_ens_tta under the same config.
- 5 Dec 04:16 P1 choice (Steps 1-2): p1_early's grid v6 on the hole-filled labels (vm_ens_tta, 22 CTs) ended 04:10:57 with no
  toggle accepted: the start configuration won (t_high 0.5, t_low 0.3, 2000-voxel removal before and after, 9 median
  passes, plug table, no closing, no plane fill; hole-filled mean 0.5305). It is field-for-field the VM's raw-label grid-v5
  config. Rule 1 b: closed config on the raw labels 0.5308062694595835 = VM raw-label grid 0.5308062694595835 (+0.0000):
  HOLDS -> merge. Plane-fill amendment: plane_fill false (nothing to check). Merged choice
  vm-results/choice_p1.json (candidate ens_tta, 128^3 avg5_128 + 192^3 wise50, mirroring, step 0.5; post-processing key
  a14ee1086b6caec6, grid v6, hole-filled labels). Step 2 c: 255 + 2 x 8.2 = 271 s per 320^3 CT, fits 420 s. Package A
  build started (SUFFIX p1f, label p1-1205).
- 5 Dec 04:30 package A (Steps 3-4): build p1-1205 (SUFFIX p1f) staged 2960 MiB (avg5_128.pth sha256 e08f90c1e9307a34,
  wise50.pth sha256 239fef61cb828ebb, weight 0.5 each); VM replay on CTs 3978531923 and 2544642863: masks differ in 2.51e-05
  and 2.85e-05 of the voxels (Dice 0.999936, 0.999871) -> REPLAY MATCH; shipped post-processing key a14ee1086b6caec6 (= the
  merged choice). Prepublish check OK (0 warnings); publish to Kaggle started (seraphimamvrazis/papyrus-surface-detection-p1f);
  submission waits until P1 is settled (Step 6).
- 5 Dec 04:33 package A published: dataset seraphimamvrazis/papyrus-surface-inputs-p1f live; notebook seraphimamvrazis/papyrus-surface-detection-p1f version 1 pushed (queued on Kaggle).
- 5 Dec 05:09 operational (Colab fc1t9): since ~04:20 every kernel call (tails, colab-sh) gets no reply ("Connection was
  lost" after the CLI's own preamble cell); the server reports the kernel idle and the session exists (A100). Training is
  unaffected (background process): the training log, pulled over HTTP (colab download), shows epoch 222 at 05:07:51; the
  watcher still forwards epoch lines over HTTP. No kernel interrupt or restart while the queue runs (an interrupt could
  reach the training's process group; standing rule: interrupt only once the queue is done). Predictions and checkpoints
  travel over HTTP; only the Drive migration's phase 2 and the unmount need the kernel (afterwards: interrupt, then retry;
  the laptop copy of the checkpoints is the primary one).
- 5 Dec 05:22 operational (Colab fc1t9): the kernel channel recovered by itself ~05:20 (a new tail runs: kernel busy, 'alive' every 20 s); no interrupt was needed. ft192c epoch 230 at 05:21:58.
- 5 Dec 05:30 package A on Kaggle: p1f version 1 COMPLETE 05:29:49 (queued 04:33, running 05:23); KAGGLE OUTPUT OK: 1 mask 320^3 uint8 [0, 1] for visible test CT 1407735 (foreground 0.0713), mirroring on, 230.1 s per CT on 2 GPUs, projected 239 min for 120 CTs = 45% of the 535-min budget (record scratch/kaggle_check/passed/seraphimamvrazis__papyrus-surface-detection-p1f__v1.ok). Not submitted: P1 is settled at the earliest after the ft192all verdict and ft192c's gates (Step 6).
- 5 Dec 06:35 Colab ft192c finished: trained 06:00:40 (250 epochs; fold 1, 757/13), final-weight and EMA predictions of the
  22 CTs (unmirrored, step 0.5) copied to prob/p22_colab_ft192c and prob/p22_colab_ft192cema (22 verified each, 06:11 and
  06:18: gate (a) met); checkpoints on <project-drive>/runs/colab-ft192c/fc1t9 (checkpoint_final_ema.pth sha256 d005db2c413b633b,
  checkpoint_final.pth sha256 4c0c117da63444ed); Drive phase 2 DONE 06:34 (verified, Drive unmounted, token removed).
  Session fc1t9 stopped by hand 06:35 (work done; no session left); colab usage: balance 294.17 CU (385.96 on 4 Dec
  12:25). Watcher scores, raw labels: ft192c final weights x15 0.4986, x6 0.5016; ft192c EMA x15 0.5000, x6 0.5039.
  Check (c) preparation done (no result yet): wise50 of ft192c sha256 ae162202b3b7147e.
- 5 Dec 06:41 result, rule 2's A/B for ft192c (clarification 1 b; EMA weights of both runs, 22 CTs, paired): x15 raw -0.0113
  (8 better / 14 worse), x15 hole-filled -0.0117 (8/14), x6 raw -0.0106 (10/12), x6 hole-filled -0.0105 (11/11). All four
  FAIL (raw needs >= -0.003; hole-filled needs > +0.003 with >= 13 better). ft192c is settled: it does not enter P1, and
  C is no P2 candidate (Step 7: P1 = A -> P2 = P2-a if ready, else the runner-up). Check (c) is not run (moot); the
  prepared wise50 of ft192c stays unused. Hole-filled training labels cost about 0.011 here (topology 0.148 vs 0.182 x15
  raw), a negative result for the report.
- 5 Dec 09:17 result, the ft192all rule (4 Dec 10:10; clarifications 2, 4, 5): ft192all trained 250 epochs on 770 cases
  (END ft192all exit=0 07:53 UTC); its wise50 (final128 + checkpoint_final, as for ft192) predicted the 9 scroll-44430 CTs
  mirrored at step 0.5 (prob/ft192all_wise50_tta). ft192all_compare.sh with A's shipped config post-p1-1205 (waiter started
  it 08:58:46): hole-filled labels -0.0022 (5 better / 4 worse, without largest +0.0003), raw labels -0.0033 (4/5).
  VERDICT ft192all ships (09:06, before 13:00): not more than 0.005 below on the hole-filled labels. Package B: VM fusion
  0.5/0.5 avg5_128_tta + ft192all_wise50_tta (9 CTs) as candidate ft192all_ens_rp; merged choice_p1all.json (A's key
  a14ee1086b6caec6, step 0.5, mirroring; 192^3 member results-ft192all fold 2 wise50.pth sha256 b7a017dfa582d849; replay
  2770853879, 2544642863); same-as-A check passed; build p1all-1205 (SUFFIX p1all) started 09:06. If B has REPLAY MATCH by
  14:00, B is P1 and A is P2 (19:24 correction, rule 5's first branch).
- 5 Dec 09:18 package B: build p1all-1205 REPLAY MATCH (scroll-44430 CTs 2770853879 / 2544642863: masks differ in 1.22e-05 / 1.26e-05 of the voxels, Dice 0.999958 / 0.999942); shipped key a14ee1086b6caec6 = A's (KEYS EQUAL); prepublish OK (0 warnings); publish started (seraphimamvrazis/papyrus-surface-detection-p1all). P1 is settled (Step 6): the ft192all verdict swapped (09:06) and B has REPLAY MATCH before 14:00; ft192c failed its A/B (06:35). P1 = B; P2 = A (rule 5's first branch; default unless withdrawn by 14:00). B is submitted once its Kaggle run is COMPLETE and checked.
- 5 Dec 09:42 P1 = B on all 22 validation CTs (report only; B was settled 09:18). VM: ft192all wise50 predicted the 13
  scroll-53997 CTs with start_ft192all.sh's settings (mirrored, step 0.5; the 9 earlier volumes hard-linked), fused 0.5 / 0.5
  after avg5_128_tta: prob/ft192all_ens_rp22, whose 9 scroll-44430 volumes are byte-identical to B's candidate
  ft192all_ens_rp. Laptop scores under A's shipped config (key a14ee1086b6caec6), mean v15:
    hole-filled: 22 CTs B 0.543248 / A 0.530516; 9 scroll-44430 (out-of-sample for both) B 0.470537 / A 0.471655 (-0.0011);
                 13 scroll-53997 (in-sample for ft192all) B 0.593587 / A 0.571265 (+0.0223)
    raw:         22 CTs B 0.544283 / A 0.530806; 9 scroll-44430 B 0.467911 / A 0.468662 (-0.0008); 13 scroll-53997
                 B 0.597157 / A 0.573830
  Reading: on unseen CTs the swap is neutral (within the -0.005 tolerance of the ft192all rule, as the single-model check
  -0.0022 said); its +0.022 on scroll 53997 is in-sample and is never reported as a gain. A's 22-CT score stays the clean
  validation figure; B's out-of-sample validation is the 9 scroll-44430 CTs (and the sealed 7). Test kit: configs/
  final_choice.json = choice_p1all.json with the laptop paths redacted (inference fields identical); configs/
  expected_scores.csv from these caches (44 rows, plan key a14ee1086b6caec6, written on the VM in final-test-1205);
  weights/SHA256SUMS written: every model file and both archives verify on the VM (checkpoints = the package recipes'
  source_sha256; archives = the handoffs).
- 5 Dec 10:28 VM test kit with the final choice (P1 = B), fresh copy of final-repo in <vm>/final-test-1205 (configs/final_choice.json,
  configs/expected_scores.csv and weights/SHA256SUMS as written today; weights linked to the VM's model folders and packages).
  check_env.sh: 40 ok, 4 warnings (the 3 M7 files exist on the VM only inside the report-only package; SHA256SUMS 12 match,
  0 differ), 0 failures. scripts/test_model.sh 1642047701: PASS in 189 s (inference 65 s with both models mirrored, scores
  107 s for both label versions). scripts/test_model.sh --workers 8 (all 22 CTs): PASS, 44 of 44 comparisons within 0.001,
  1,485 s (plan 5 s, hole-filled labels 28 s and identical to the shipped set, inference 868 s, scores 435 s, panels 147 s);
  means hole-filled 0.543248 and raw 0.544283 = the laptop scores of prob/vm_ft192all_ens_rp22. Outputs (masks, panels,
  scores, report, logs) archived to <project-drive>/runs/vm-testkit-1205-archive/testkit-1205.tar.zst (SHA-256 45c91f051198cf66, both
  ends) and unpacked in vm-results/testkit-1205b. The 2-CT --test of the 106-volume kit passed for m7only-1204b, p1all-1205
  and p1-1205 (VM vs laptop official scores within 1e-6; worst 1.1e-16). M7 scored under A's shipped config (report-only,
  in-sample): hole-filled 0.6561, raw 0.6716.
- 5 Dec 10:48 report-only audits with the frozen packages (nothing chosen from them). (1) Shift test of the 4 Dec audit,
  same method (as_run/audit/shift_final.py, shift_final_out.txt), on the 22 validation probabilities: scroll 44430 best
  offset (+1, +1, +1) on 9 of 9 volumes for package 2 (mean voxel-Dice gain 0.032 from 0.339) and for package 1 (0.038
  from 0.334); scroll 53997 varies (4 and 5 distinct offsets, zero on 2 and 3 of 13). (2) In-sample check on the 4
  training volumes of the 4 Dec audit (as_run/audit/insample_final/): package 1's ensemble, mirrored, voxel Dice
  0.50-0.85 (mean 0.629; epoch-2,800 EMA 0.554, M7 0.785, both unmirrored); 128^3 member 0.49-0.83, 192^3 member
  0.51-0.85; best offset within one voxel. Final review panels of package 1 drawn from the VM test's deployed masks with
  M7 on identical slices (vm-results/panels-final-1205, both label versions, all 44 label and mask guards ok); repo
  subset in docs/figures/review-final (thumbnails of all 22, full panels of 5 volumes). Paper figures regenerated
  (training curve to epoch 3,999 plus ft192; validation trend to ep 3,900 plus ft192; new per-volume dot plot).
- 5 Dec 11:11 deliverables (no model or package change): release archive runs/release-1205/panels-final-1205.zip (88
  panels + indexes, 184 files, 280.6 MB, SHA-256 d081e138b4d7560e) uploaded to the VM (checksums equal) and unpacked
  in <vm>/results/panels-final-1205/ (88 PNG), as docs/figures/review-final/README.md states. Final repo:
  docs/figures/review-test (development renders) moved to local-only; as_run/laptop gets the as-run copies that built
  both packages (build_from_choice.sh of 5 Dec 00:07, make_p1_choice.py, b_ft192all.sh, ft192all_compare.sh,
  pull_vm_prob.sh; VM address, key and drive paths redacted); MANIFEST.md: 313 files, 0 differences. Deck restructured
  (selection path 128^3 -> 192^3 -> ensemble = package 2 -> package 1 with its in-sample note; panel slide on the median
  unseen volume 2770853879); paper and deck draft builds clean (25 and 23 pages). Kaggle p1all v1 still QUEUED.

## Weekend research follow-up (written 5 Dec 11:26, before any of its results)
Plan: online research for weekend-feasible gains; anything valid and robust that it finds is started. Running: a
research sweep (top-team write-ups, forum, literature, metric analysis; critique; independent verification) and
report-only post-processing tests on package 2's validation probabilities (prob/vm_ens_tta, shipped config + one
operation, scratch/try-1205): bridge cut split_core 0.8 / 0.7 (in the code, never tried on the final probabilities;
grid v6 did not include it) and ridge thinning (new: keep mask voxels where the sigma-1 smoothed probability is maximal
along the Hessian normal, dilate by r = 1 or 1.5 inside the mask, plug table, dust 2,000; labelled sheets are 1.5-2.2
voxels thick, ours 3.9 on volume 2770853879). Package 2's Kaggle submission is held until this is decided.
Acceptance bar for any change (all must hold, fixed now): paired v15 gain >= +0.005 on the 22 volumes (hole-filled
labels) AND better on >= 14 of 22 AND a positive mean on each scroll (53997 and 44430) AND not negative on the raw labels
AND no volume worse by more than 0.03 AND the Kaggle time fit holds; then confirmed on package 1's probabilities
(prob/vm_ft192all_ens_rp22) on the 9 scroll-44430 volumes (positive mean). If two variants pass, the higher mean ships.
If one passes: package 2 becomes package 1 + the change (same models, a clean A/B on the hidden test), built and
replayed like every package (REPLAY MATCH, keys checked), and submitted as the second submission. If none passes,
package 2 = A is submitted as planned.

## 5 Dec 11:49 Runner-up global interpolation on our probabilities (registered before any result)
- Source: the 2nd-place write-up says their unselected global-interpolation submission scored 0.631 private (above
  0.62702); our pinned port is nnunet_comparison/runnerup_global.py (notebook 300668972, already in the repo, credited).
  Earlier evidence: +0.069 on their own probabilities (2 CTs, 26 Nov), -0.004 on M7 probabilities (2 CTs, raw labels).
- Arms on package 2's probabilities (prob/vm_ens_tta, 22 validation volumes): rg_pub = the published recipe
  unchanged; rg_base = our shipped mask as the base segmentation, then the published fill/crop/fit/cleanup with the
  published 0.5/0.7 alternatives. Baseline = the shipped config recomputed in the same run (parity check against the
  shipped cache). Scripts: scratch/try-1205/gen_rg.py, score_masks.py, run_rg.sh.
- Judged by the 11:26 bar (hole-filled labels primary; raw labels not negative), plus rule 7: post-processing time
  doubled for the T4 CPU must keep the package <= 420 s per CT. If the gain passes but the time does not, the
  published parallel component processing (4 Kaggle CPUs) is measured before any decision.

## 5 Dec 12:02 Reliability gate on the fitted sheets (registered after seeing 12 of 22 rg_base volumes, no gated result)
- Observation that motivated it: rg_base on 12 volumes = +0.0007 mean, better on 4/12; one volume +0.097 (TopoScore
  +0.33), losses up to -0.041 from Surface Dice and VOI drops (fits that leave the visible sheet or touch a neighbour).
- Rule (proposed: accept a patch only if stable and clear of neighbouring wraps), label-free, thresholds
  fixed here from the metric's own SurfaceDice tolerance tau = 2 voxels, not tuned: each component C of our shipped mask
  (26-connected) owns the fitted voxels whose nearest shipped voxel lies in C. C keeps its fitted version only if
  (a) >= 95% of C's voxels lie within 2 voxels of that fitted version and (b) no fitted voxel that C adds lies within
  2 voxels of another shipped component; otherwise C reverts to its shipped voxels.
- Arm rg_gate = the gated rg_base, one variant, judged by the 11:26 bar like the others (scratch/try-1205/gate_rg.py).

## 5 Dec 12:08 Add-only fitting (registered after the rg_base/rg_pub results, before computing it)
- Results so far (22 closed): rg_base -0.0043 (7/22 better; topo +0.018, sdice -0.020, voi -0.008); rg_pub -0.0058
  (6/21). Both fail. Label diagnosis (not used by any rule): on the worst volume the fit removed 374k voxels, 56% of
  them within 2 voxels of the labelled surface; most other changes lie in ignored voxels.
- Variant rg_union = shipped mask OR rg_base mask (keep every shipped voxel, add only the fitted patches; the contact
  check found no added voxel within 2 voxels of another component). One variant, the 11:26 bar.

## 5 Dec 12:10 Research candidates queued on the VM (registered before any result)
- From the weekend research (forum/write-ups, before its synthesis): x_shell = blank the 3-voxel face shell, then dust
  2000 (2nd place); x_octant = remove components < 10 voxels inside each scorer octant (9th place); x_gauss = Gaussian
  sigma 1 smoothing of the binary mask, threshold 0.5, then plug table and dust (9th place); logit = log-odds mean of
  the two package-2 members (avg5_128 tta, wise50 tta) instead of the probability mean, shipped post-processing
  unchanged (1st place: logit averaging better on private). Each judged by the 11:26 bar on package 2's members.
- Not tested, on integrity grounds: inserting an artificial cavity to collect TopoScore's empty-dimension credit.

## 5 Dec 12:14 Test-like validation labels rebuilt from the host's description (registered before any score on them)
- Finding (weekend research, forum; host's pinned reply in discussion 672996, read directly): the hidden-test labels
  were fixed with minimal voxel change: anomalous-Betti regions detected, small cavities filled automatically, tunnels
  filled automatically when not disrupting (otherwise closed, then filled), the rest by hand. Our data/val_closed
  labels instead apply a global 3x3x3 closing (a participant's snippet in 671160): it merges sheets (fewer true
  components in 19/22) and adds tunnels in 8/22 (2813533679: 0 -> 18), so it undervalues tunnel removal.
- New labels data/val_minfix (scratch/make_minfix_labels.py), made from the raw labels only, no prediction used:
  per 6-connected sheet (the metric's foreground connectivity), a 3x3x3 closing of that sheet alone; a closing voxel
  is kept only if it is outside ignored voxels and not within one voxel (26-neighbourhood) of another sheet (no
  merges); then enclosed cavities filled (26-connected background, as the metric). Checked with topo_proxy per tile.
- Decision rule from here: the 11:26 bar applied on data/val_minfix (primary), and the candidate must not lose more
  than 0.005 paired on data/val_closed (the earlier proxy); raw labels are report-only (their porous holes are absent
  from the test labels, so they penalise any hole filling by construction). Every arm already run is re-scored once
  on val_minfix; no new variant is designed from val_minfix results.

## 5 Dec 12:16 Last variant: add-only local fitting (registered before any val_minfix score)
- rgl_union = shipped mask OR rgl_base mask (the runner-up's local patch fitting on our mask, add-only), the
  combination of the two best closed-label results so far (rgl_base +0.0033, rg_union +0.0046; both fail the bar).
  No further variants; all arms are then scored once on data/val_minfix under the 12:16 rule above.

## 5 Dec 12:22 P1 re-push hedge (clarification 11, registered suffix p1all2)
- p1all v1 has been QUEUED since 09:21 (3 h; earlier queues 6-84 min). Same package re-bound as p1all2 (payload files
  byte-identical, only the two metadata files differ), pre-publish check OK, published now while v1 stays queued.
  Whichever starts first is used for P1; the other is left alone or cancelled. P1 is still submitted at most once.
- 5 Dec 12:27 p1all2 version 1 pushed and RUNNING at 12:25:59 (v1 of p1all still QUEUED: a stuck entry, not the queue). P1 is taken from p1all2 v1 after check_output.sh; p1all v1 is not used.

## 5 Dec 12:32 Results on data/val_minfix (rule 12:14) for the fitting family: all fail
- shipped 0.5322 (closed 0.5305). Paired vs shipped on 22 volumes:
  rg_base +0.0039 (8 better / 13 worse, worst -0.0417); rg_pub -0.0043 (8/14); rg_gate +0.0063 (3/16);
  rgl_union +0.0068 (11/8, worst -0.0019, without largest +0.0025, 44430 +0.0016, 53997 +0.0104): fails the 14/22 count.
  (rg_union and rgl_base on val_minfix still scoring; recorded when done.) The bar is not relaxed.
- Diagnosis (label-based, report-only, not used to choose): tile-summed Betti counts of the shipped masks before the
  scorer's ignore blanking: median 14 tunnels, after blanking 115 (labels: 0 in 16/22); fragments < 50 voxels after
  blanking up to 795 per volume. Sheet thickness away from ignored voxels: labels median 3.16 voxels, shipped 4.17
  (53997 ~4.0, 44430 4.1-6.0). So tunnel filling on our mask cannot reach most scored tunnels; thinner sheets can.

## 5 Dec 12:32 New candidate from the research sweep (proposed 12:03, before any val_minfix score): homotopic peel
- Op hpeel(tau, layers), after the full shipped pipeline (try_extra2.py harness, then plug table + dust 2000 as the
  other ops): per layer, candidates = boundary voxels of the mask at the start of the layer (6-neighbour background)
  with p < tau, not within 1 voxel of the volume border or of the scorer's octant cuts; processed in the 8 parity
  subfields (no two candidates of a subfield are 26-adjacent, so simultaneous removal is exact); a candidate is removed
  only if it is a simple point under both (6,26) (TopoScore's convention) and (26,6) (VOI's 26-connected objects),
  tested with a precomputed 2^26 lookup table (Bertrand-Malandain topological numbers). Label-free, deterministic.
- Unit checks before any score: the LUT agrees with a brute-force Betti test on random 5^3 windows; after the peel the
  untruncated mask's tile-summed Betti numbers and 26-component count are unchanged on 3 volumes.
- Grid, fixed now: tau in {0.5, 0.7} x layers in {1, 2} (4 cells), on prob/ens_tta (P2 = A's probabilities) with the
  shipped config. Selection: the cell with the best val_minfix mean. Adoption: that cell passes the 11:26 bar on
  val_minfix and loses <= 0.005 paired on val_closed; Kaggle time fits (peel time x2 within rule 7). Deadline: if it
  has not passed by 17:00, P2 = A (p1f v1) is submitted. No further candidates after this one.
- 5 Dec 12:35 P1 SUBMITTED: seraphimamvrazis/papyrus-surface-detection-p1all2 v1 (KAGGLE OUTPUT OK, 241.3 s/CT on 2 GPUs, projected 251 of 428 min; render <work>/kaggle/render-1205/p1all2_v1_1407735.png visually correct). Submissions used: 1 of 2.
- 5 Dec 12:39 hpeel unit checks passed before any score: simple_lut_626_266.npy (sha256 842c2667...) 0 false-simple in 30,000 random windows vs brute-force Betti (both conventions); on 2626593634/2808420551/1176487902 (tau 0.7, 2 layers) tile Betti and 26-component counts unchanged, removed 37-50% of voxels, 0.6-2.4 s per volume. Grid launched on the VM.
- 5 Dec 12:39 val_minfix, remaining fitting arms: rg_union +0.0042 (10 better / 11 worse, without largest -0.0003); rgl_base +0.0065 (11/8, without largest +0.0021). Both fail the 14/22 count; the fitting family is closed.
- 5 Dec 12:43 check of the 12:14 label rule: in all 22 val_minfix labels every 6-connected sheet holds exactly one raw-label sheet (sheet counts equal, 0 merges).

## 5 Dec 12:59 hpeel grid on val_minfix: rejected; P2 = A
- Paired vs shipped (22 volumes): tau 0.5 / 1 layer -0.0008 (11 better / 11 worse, worst -0.0312); 0.5 / 2 -0.0019
  (11/11); 0.7 / 1 -0.0018 (12/10, worst -0.0392); 0.7 / 2 -0.0043 (8/14). Selected cell (best mean) 0.5 / 1 fails the
  bar. Terms of the selected cell: Topo -0.0040, SurfaceDice +0.0041, VOI -0.0030: preserving the mask's own topology
  does not stop the ignore blanking from fragmenting thinner sheets.
- No further candidates (12:32). P2 = package A (p1f v1: COMPLETE, KAGGLE OUTPUT OK 05:30, render correct), submitted
  after 14:00 unless withdrawn (Sat 14:00 block); then audit7 freeze + sealed run, then ext106.
- The closed-label cells of the grid finish on the VM for the record (report-only).

## 5 Dec 13:10 Amendment: one more candidate family from the completed research sweep (registered before any result)
- Why the 12:32 "no further candidates" is amended: the research sweep started at 11:26 finished at about 13:15,
  after that line was written; its ranked list holds one untested, training-free candidate, and the standing
  plan is to initiate anything valid and robust that the research finds. The bar and the label rules are
  unchanged (11:26 bar on data/val_minfix, <= 0.005 paired loss on data/val_closed, raw report-only, Kaggle rule 7).
  This adds 3 looks at the same 22 volumes; the strict bar (>= +0.005 and >= 14/22) stays the guard.
- Candidate: larger inference tiles with the frozen weights (3rd place: trained 128^3, inferred 192^3; 5th place:
  whole-volume inference; 8th place: 224-288^3 tiles). Same members as package A (avg5_128.pth, wise50.pth), tile step
  0.5, 8-flip mirroring, 0.5/0.5 probability mean, A's shipped post-processing (post-p1-1205.json, key a14ee1086b6caec6).
  Arms, fixed now: A = 128^3 member at 192^3 tiles + 192^3 member at 192^3 (as shipped); B = both members at 256^3;
  C = 128^3 member at 128^3 (as shipped) + 192^3 member at 256^3. Selection: best val_minfix mean of A/B/C.
  Adoption: the 11:26 bar on val_minfix, closed-label loss <= 0.005, then package 1's ft192all member at the same tile
  size on the 9 scroll-44430 volumes must give a positive mean (11:26 rule), then the Kaggle time check. If adopted:
  P2 = package 1 + the tile change (same models, clean A/B), built, replayed and checked like every package.
  Deadline unchanged: if no arm has passed by 17:00, P2 = A (p1f v1) is submitted. No further candidates.
- Scripts: scratch-1205/sheet_predict_tile.py (sheet_predict.py + --tile overriding the predictor's patch size),
  run_vm_tiles.sh (VM A100: predictions, fusion with fuse_probs, scoring with try_extra3 op identity).
- 5 Dec 13:18 hpeel grid on val_closed (report-only, after the rejection): 0.5/1 +0.0002 (12/10), 0.5/2 -0.0006 (12/10), 0.7/1 -0.0002 (12/10), 0.7/2 -0.0020 (9/13). Re-score of the 11:26 arms on val_minfix (12:14 rule): ridge r 1 0.5294 (shipped 0.5322); the rest follows.

## 5 Dec 13:20 Correction of a source attribution (no rule or result changes)
- The 4 Dec 09:00 entry calls the 3x3x3 closing "the organizers' published fill". Checked against the threads: in
  671160 and 672634 no organiser describes the fix as a closing; the closing was proposed by participants (671160,
  comments 3399990 and 3404221), and the organisers' own account (672996, comment 3405125) is a minimal, Betti-guided
  repair. The 1.34% figure is our own count over the training set. Paper (Sections 2.2, 10, abstract), deck, README,
  TESTING.md and tools/make_closed_labels.py corrected; the sheet-wise labels are in tools/make_minfix_labels.py
  (reproduces data/val_minfix voxel for voxel on the 3 volumes checked; 4 unit tests).
- 5 Dec 13:25 two details of the 13:10 entry, corrected here rather than edited (no rule changes): the research sweep
  ended at about 13:10 (106 min after its start), just before that entry was written, not "about 13:15"; and the
  8th-place team inferred at the tile sizes it trained on (224-288^3, Kaggle 679248), so it is not evidence for
  inferring larger than trained. The paper cites the 3rd and 5th place only.
- 5 Dec 13:28 re-score on val_minfix (report-only, 12:14 rule): ridge r 1 -0.0028 (10 better / 12 worse), r 1.5 -0.0027
  (9/13); bridge cut 0.7 -0.0019 (7/11, 4 unchanged); 0.8 pending. Tile arms: predictions and fusion done (VM 12:27),
  scores running; package 1's ft192all member at 256^3 on the 9 scroll-44430 volumes is being predicted for the
  confirmation step (scored only if an arm passes).
- 5 Dec 13:31 re-score on val_minfix complete: bridge cut 0.8 -0.0002 (5 better / 12 worse, 5 unchanged). All 11:26 arms
  stay below the bar on the sheet-wise labels.
- 5 Dec 13:33 results of the four cheap 11:26 operations, paired from the score caches (val_closed / val_minfix; better /
  worse volumes): shell +0.0000 / +0.0000 (1 volume changed); octant +0.0001 (6/0) / +0.0002 (6/0); gauss -0.0003
  (8/14) / -0.0003 (8/14); logit +0.0005 (15/7) / +0.0001 (14/8, worst -0.0333). All below +0.005: rejected. (The
  paper's earlier draft had octant's two values swapped and gauss closed at -0.0002 from the run means; corrected.)
- 5 Dec 13:33 tile arm A (128^3 and 192^3 members both at 192^3) on val_minfix: -0.0091 (9 better / 13 worse, worst
  -0.1123 on 3090197578, without largest -0.0042; Topo -0.0284, SurfaceDice -0.0021, VOI +0.0005; 44430 -0.0081,
  53997 -0.0098). B and C scoring.
- 5 Dec 13:36 tile arm B (both members at 256^3) on val_minfix: -0.0016 (9 better / 13 worse, worst -0.1207 on
  3090197578, without largest +0.0041; Topo +0.0037, SurfaceDice -0.0093, VOI +0.0016; 44430 -0.0078, 53997 +0.0027).
  Fails the bar. C scoring.

## 5 Dec 13:40 Tile amendment: no arm passes; P2 = A
- val_minfix, paired vs shipped (22 volumes): A -0.0091 (9/13); B -0.0016 (9/13); C (128^3 member at 128^3 as
  shipped, 192^3 member at 256^3) +0.0059 (13 better / 9 worse, worst -0.0153, without largest +0.0015; Topo +0.0183,
  SurfaceDice -0.0007, VOI +0.0019; 44430 -0.0022, 53997 +0.0115). Selected (best mean): C.
- 11:26 bar on C: gain +0.0059 >= +0.005 yes; >= 14/22 better NO (13); positive on each scroll NO (44430 -0.0022);
  no volume worse than -0.03 yes (-0.0153). C fails; the bar is not relaxed. Not adopted; the confirmation step with
  package 1's members is not part of any decision (it may be scored once, report-only, for the record).
- P2 = package A (p1f v1), submitted after 14:00 as registered; then audit7 freeze + sealed run, then ext106.
- 5 Dec 13:43 report-only, after the decision: package 1's members (avg5_128 at 128^3 + ft192all wise50 at 256^3 = arm
  C's tiles) on the 9 scroll-44430 volumes: -0.0002 against package 1 as submitted (2 better / 7 worse, worst -0.0066;
  Topo +0.0031, SurfaceDice -0.0050, VOI +0.0016). C would also have failed the registered confirmation step.
- 5 Dec 13:53 tile arms on val_closed (report-only after the decision): A -0.0088 (10/12), B -0.0036 (8/14), C +0.0052
  (12/10, worst -0.0151; 44430 -0.0013, 53997 +0.0098). VM TILES ALL DONE (VM 12:52).
- 5 Dec 14:00 P2 SUBMITTED: seraphimamvrazis/papyrus-surface-detection-p1f v1 = package A (p1-1205; KAGGLE OUTPUT OK,
  230.1 s/CT on 2 GPUs, projected 239 of 428 min), submission ref 59391908, message "Package 2, own models only: ...".
  Submissions used: 2 of 2 (no further submission). Next: audit7 freeze + sealed run (laptop GPU), then ext106 (VM).
- 5 Dec 14:02 audit7 freeze (scratch/audit7/frozen_packages.tsv): P1 p1all-1205 (asset 43c7c986ae69e5f4 = the asset of
  the submitted p1all2 v1), P2 p1-1205 (asset 3cc591a864359d73 = submitted p1f v1), REF m7only-1204b (public M7,
  flagged in_sample). Sealed audit started 14:01 on the laptop GPU (reserve opened once, all three in one call; log
  logs/audit7-sealed.out). ext106 frozen list written; --check OK for all three; report runs started 14:02 on the VM,
  one package at a time (logs/ext106_<label>.out). Both are report-only: nothing is chosen or changed from them.

## 5 Dec 14:43 Package 3 (192³ member fine-tuned on all 786 volumes): registered before either Kaggle score is known
(P1 59388870 and P2 59391908 both PENDING at 14:42:45; nothing about the hidden test is known.)
- Proposal: train on all 786 public volumes, as the winners did. A new 4,000-epoch 128³ run (~36 h at 32 s
  per epoch) plus the 192³ fine-tune and packaging ends after the Monday 18:00 freeze: not attempted.
- P3 = package 1 with one change: its 192³ member is the ft192all recipe unchanged (start <vm>/snapshots/
  final128.pth, epoch 4000; 3d_fullres_192; LR 0.005, 10-epoch warm-up, poly decay to 250 epochs; EMA as ft192all;
  raw labels; wise50 interpolation exactly as ft192all's) trained on all 786 volumes: new split fold 3 = fold 2's 770
  cases + the 16 volumes of scroll 44430 (9 validation + 7 sealed; the 7 sealed are added only after the sealed audit
  has scored all three frozen packages). Everything else as package 1: 128³ member avg5_128 (fold 1), weights 0.5/0.5,
  step 0.5, mirroring, post-processing key a14ee1086b6caec6. No tuning and no checkpoint choice: no labelled public
  volume is left out for it.
- Submission rule, fixed now: P3 is submitted as a third late submission only if (a) a third submission is explicitly
  approved and (b) P1's private score exceeds P2's by more than 0.004 (the run-to-run band of docs/claims.md,
  Section 4). P1 and P2 differ only in the 192³ member's training data (770 against 757 volumes: + scroll 53997), so
  P1 - P2 is the one available measurement of what added volumes from new scrolls buy on the hidden test. Otherwise P3
  is not submitted and is reported as trained only.
- If submitted, P3 is reported as a third submission made after the first two scores were known; the headline stays
  package 1 (docs/claims.md, Section 4.5). Before any submission: the same packaging, VM replay and hosted-time checks
  as P1 and P2.
- The 106 external volumes are never used for training or for this decision (they may be the released test set).
- 14:44 Decision: the 786-volume fine-tune goes ahead and a third submission is approved. Condition (a) is met; condition (b) (P1 - P2 > 0.004 on the private leaderboard) still decides.
- 14:52 build_from_choice.sh: suffixes p3 (package 3) and p32 (its re-push) registered; backup vm/build_from_choice.sh.bak_1205p3.
- 14:57:31 sealed audit finished (RESERVE_STATUS; REF m7only-1204b in-sample 0.6484 raw / 0.6397 closed). 14:58 the
  7 sealed volumes uploaded to the VM (SHA-256 equal on both ends); 14:59 preprocessed (prep786.py verify reproduced
  stored case 1108059824 bit for bit beforehand), fold 3 = 786 train / 13 val; 14:59:01 FT786 START (ft192all recipe).
- 15:30 ft786 runs at 165-173 s per epoch (epoch 10 at 14:27 UTC) while sharing the A100 with the ext106 replay (ft192all
  alone: 90 s). Expected end ~00:10 (ext106 done ~21:00, then full speed); pausing ext106 would gain ~2.5 h on training
  only and risk the ext106 loop, so both keep running. P3's Kaggle score, if the rule submits it, arrives Sunday morning.
- 16:55:41 ext106 p1all-1205 complete on the VM (report-only; 106 organizer volumes): MEAN raw v15 0.606427 (topo 0.360411,
  sdice 0.865607, voi 0.558118); closed v15 0.609741 (topo 0.366622, sdice 0.865102, voi 0.562766). The laptop pull failed
  (rsync over the Windows ssh client: "write failed 11", "protocol incompatibility"; VM results intact).
- 17:00 scratch/ext106/ext106.sh pull replaced (backups .bak_1205pull, .bak_1205pull2): the VM lists the files with rsync's
  own filter (dry run, same exclusions), packs one tar, the laptop downloads it with Windows scp.exe (vm/vm_get.sh) and
  compares SHA-256 before unpacking; 7 pull-related sandbox tests pass. 17:04 ext106.sh --pull p1all-1205: 303 entries
  (119 MB), tar SHA-256 equal, RESULTS.sha256 verified on the laptop copy (279 files). The running p1-1205 driver keeps
  the old code (open file); if its pull fails: ext106.sh --pull <vm>/ext106/p1-1205.
- 17:50 docs/claims.md: dated addendum to Section 1 written before either private score was known (P1 and P2 still
  PENDING): records the 14:43 package-3 rule as a departure from the two-submission limit (decided after both scores,
  always reported, never the headline); Section 7 table gets a package-3 row. White paper 9.5 points to it. Trigger:
  the 5 Dec pre-audit (17:06-17:49) found the conflict between claims.md Section 1 and the 14:43 rule.
  17:51:03 Kaggle CLI check after the addendum: 59388870 PENDING, 59391908 PENDING (no private score visible).
- 17:52 registered before any package-3 result and before either private score is known: package 3 (stage p3-1205), once
  built and its replay check passed, is scored once on the 106 organizer volumes (ext106 kit; label added to
  scratch/ext106/frozen_packages.txt after the build), report-only, whatever the Kaggle decision. It informs no decision:
  the third-submission rule (14:43) depends only on the private scores of packages 1 and 2.
- 18:02 docs/claims.md: two further dated notes written by the document fix round (Section 5: the required sentences
  accompany every Section 4 wording, including 4.2, which omits the encoder sentence; Section 8: the fused package's
  credit line is out of date: prepared as a dry run, never built or submitted). Kaggle CLI check 18:24:35: 59388870
  PENDING, 59391908 PENDING, so both were pending at 18:02 (a completed score does not return to PENDING).
- 18:26 the two 18:02 claims.md notes reworded before either private score is known (P1, P2 still PENDING per the
  watchers): "this section" -> "Section 5 above"; "M7 is in neither submitted package" -> "in no submitted package"
  (stays true if package 3 is submitted). Documents: "either/neither submitted package" -> "any/no submitted package".
- 18:26 before either private score (both PENDING): claims.md Section 5 note made exact for the abstract (the wording opens
  the results item unchanged, followed only by the sentence it lacks: the encoder sentence for 4.2); the results slide
  gets the claim sentence unchanged (slide value CLAIM_SLIDE) next to the Section 5 sentences, as claims.md line 3 requires.
- 19:11:47 Kaggle: package 1 (59388870, papyrus-surface-detection-p1all2 v1) COMPLETE: public 0.58107, private 0.61368
  (CLI CSV columns publicScore, privateScore checked at 19:12). Rank equivalent 11 of 1,391 (top 0.8%; 10 teams above,
  no tie; 11th place scored 0.61365). 0.01334 below the 1st-place 0.62702, so claims.md Section 4.2, second bullet
  (P1 <= 0.62302). Package 2 (59391908) still PENDING; the 14:43 package-3 rule waits for its private score.
- 19:20:13 Decision: one fourth late submission is approved for a stretch package (a higher score for our own model)
  if the evidence review finds a feasible plan; any further submission needs a new
  approval. The package-3 rule (14:43) is unchanged. Before any stretch result: a decision rule and a claims.md
  addendum are written and logged; package 1 stays the headline; every submission is reported.
- 20:22:33 Kaggle: package 2 (59391908, papyrus-surface-detection-p1f v1) COMPLETE: public 0.57989, private 0.61270
  (rank equivalent 13 of 1,391). Package-3 rule (14:43), applied at 20:23: P1 - P2 = 0.61368 - 0.61270 = +0.00098
  (five decimals) <= 0.004 -> package 3 is NOT submitted. It is still built and scored once, report-only, on the 106
  external volumes (rule of 17:52). The fourth submission approved at 19:20 is not used for package 3 (that would undo
  the 14:43 rule); it is reserved for a stretch package with its own rule, registered before its results.
  Reading: the 13 volumes of scroll 53997 added to the 192^3 member's training changed the private score by +0.001,
  inside the 0.004 band, so more training volumes of the same kind are not the lever.

## Package 4: one pre-registered measurement of a 256^3-patch member (written 05 Dec 20:53 CET, before ft256 exists)

Status at writing: both private scores are known (P1 0.61368, P2 0.61270; Kaggle CLI at 20:53: 59391908 COMPLETE, public 0.57989, private 0.61270; 59388870
COMPLETE, public 0.58107, private 0.61368); package 3 is not
submitted (P1 - P2 = +0.00098); one further submission was approved at 19:20 (entry
19:20:13). Evidence review of 5 Dec 19:12-20:40 (four evidence reviews, three independent plans,
a synthesis and an independent check): no lever that fits before the Monday freeze can credibly close the 0.01334 gap
(most of it is base-model fit: M7 saw about 4.2x our large-patch voxel-samples); the one feasible lever with outside
evidence is a 256^3 fine-tune (1st-place write-up: two FT-256 members 0.620 private against a single FT-192 0.614,
post-processing not isolated). A public test-set probe (Kaggle discussion 679224, read only as context) reports 110 test
volumes, about 71% from the training scrolls, none from scroll 53997 and 4 from 44430: our two validation scrolls are
out-of-distribution for most of the test, so no local set can show an in-distribution gain.
- R1 design: P4 = package 2 with its 192^3 member replaced: avg5_128 (fold 1, 128^3 tiles) 0.5 + ft256 wise50 (fold 1,
  256^3 tiles) 0.5, probability mean, 8-flip mirroring, tile step 0.5, P2's frozen post-processing (key
  a14ee1086b6caec6). Only the 192^3 member changes, so P4 - P2 on the private board measures a 256^3 member against a
  192^3 one; two members keep the Kaggle runtime near P2's.
- R2 training: ft256 = ft192's recipe with 3d_fullres_256b1 (256^3 patches, batch 1): fold 1 (757 training volumes,
  none of the 22 validation volumes), init snapshots/final128.pth, 250 epochs, LR 0.005, warm-up 10, EMA 0.9998,
  compile, 16 workers, checkpoint every 5 epochs (vm/start_ft.sh with FT_TAG=ft256 FT_CFG=3d_fullres_256b1), started
  when ft786 logs its END line, no start after Sun 6 Dec 03:00 CET. wise50 = mean of final128.pth and ft256's
  checkpoint_final.pth. No checkpoint choice, no early stop; a crash is resumed from its last checkpoint (up to 3x).
- R3 local measurement (always reported): ft256 wise50 predicts the 22 validation volumes mirrored at step 0.5 with
  256^3 tiles; P4's fusion with the cached avg5_128 mirrored probabilities gets the frozen post-processing; official
  v15 on val_minfix (primary, 12:14 rule), val_closed and raw labels, paired against P2 as shipped (prob/vm_ens_tta),
  per scroll and without 1642047701.
- R4 breakage screen, the only local gate: P4 is not submitted if, against P2 on the 22 volumes, its val_minfix mean or
  its val_closed mean is lower by more than 0.015, or more than 3 volumes are worse by more than 0.05 on val_minfix. A
  broken model loses far more than 0.015 (about 3x the 0.0045 seed noise); a local gain is not required, because the
  validation scrolls cannot show the in-distribution effect that matters for this test. Submission is therefore not a
  claim of a local gain, and is reported that way.
- R5 technical gate: build with SUFFIX p4 (re-push p42) from P2's choice with the 192^3 slot swapped to ft256; the
  avg5_128 member byte-identical to P2's (SHA-256 e08f90c1e9307a34...), post-processing key equal to P2's; offline
  replay of the notebook cell REPLAY MATCH on 2 validation volumes; prepublish check OK; hosted visible-test run
  COMPLETE with KAGGLE OUTPUT OK, mirroring on for both members, 0 empty fallbacks and at most 380 s per volume (one
  re-run allowed if the first measurement is above 380 s); the output mask rendered and checked by eye.
- R6 cut-off: submitted by Sun 6 Dec 18:00 CET, else reported as trained and not submitted, with all numbers.
- R7 reporting: package 1 stays the headline. P4 is reported whatever it scores (claims.md Section 7, white paper,
  slide 18) as the last own-model submission, made after the private scores of packages 1 and 2 were known as one
  pre-registered measurement of a 256^3 member, with the R3 numbers next to it (gain or not); wording as claims.md 4.5.
- R8 isolation: no external-volume (ext106) number of ft256 or P4 is computed before the submit / no-submit decision is
  logged; package 3's report-only ext106 run (17:52 rule) also waits until then. ext106 and the sealed reserve decide
  nothing.
- R9 this is the one further submission approved at 19:20; any other needs a new approval.
- Correction to the 20:22 "Reading": the probe reports no scroll-53997 volume in the test, so P1 ~ P2 (+0.00098) was
  expected whatever the 53997 volumes are worth; the reading is withdrawn. The probe also lists 106 of ext106's IDs
  among its 110, so the ext106 numbers are very likely test-set numbers: report-only, never independent evidence, and
  M7's ext106 score is not a claim about M7 on the test set (claims.md Section 6).
- 21:06 package 4 tooling (no ft256 number exists): VM ft256/start_ft256.sh armed 20:57 (waits for ft786's END line;
  ft192's recipe with 3d_fullres_256b1; wise50 = mean(final128, checkpoint_final), last checkpoint's metadata so the
  configuration is 3d_fullres_256b1); ft256/post_ft256.sh + r4_verdict.py (R3 numbers, R4 verdict; r4_verdict.py tested
  on synthetic caches: unchanged -> PASS, -0.02 everywhere -> FAIL on both means, 4 volumes at -0.06 -> FAIL on the
  count). make_p1_choice.py --swap-192-config (the swapped member's configuration; must match the folder name);
  pkg_policy.py and vm/build_from_choice.sh accept p4 / p42; p4dry is a build-only dry-run suffix the submission policy
  refuses. CC2 (scratch/ft256/dry_p4.sh): stand-in = ft192 wise50 relabelled 3d_fullres_256b1 in results-ft256dry,
  predicted at 256^3 tiles on the two replay CTs (3978531923 320^3, 2544642863 256^3), merged choice_p4dry.json = P2
  apart from the 192^3 slot; build p4dry-1205 (never published) running. Test-only: nothing in it is evidence.
- 21:12 correction to the 20:53 entry's evidence sentence (the rules R1-R9 are unchanged): in the 1st-place write-up the
  0.620 private score is their Set 1, an ensemble of the 128^3 base, a 192^3 fine-tune and two 256^3 fine-tunes, against
  0.614 for the 192^3 fine-tune alone with basic post-processing; their winning Set 2 (0.627) holds one 256^3 fine-tune
  (weight 0.18). Ensemble size, threshold and post-processing differ, so the 256^3 share is not isolated. White paper
  Section 9.6 worded this way.
- 21:19 ext106 p1-1205 (report-only): the VM run completed at 20:45 (STATUS complete); the laptop pull by the chain's
  old driver code failed at 21:15 (rsync "write failed 11", broken pipe), as foreseen at 17:00; re-attached with
  ext106.sh --pull <vm>/ext106/p1-1205 (tar + SHA-256 compare). The chain went on to m7only-1204b.
- 21:25 CC2 result (test-only, stand-in weights; no ft256 number exists): build p4dry-1205 REPLAY MATCH on the VM GPU
  (3978531923: 2 of 32,768,000 mask voxels differ, Dice 1.000000; 2544642863 ok); staged members: avg5_128 source
  SHA-256 e08f90c1e9307a34... = package 2's, second member configuration 3d_fullres_256b1 (read from the checkpoint);
  post-processing, step and mirroring equal to package 2's. Laptop replay of the same cell: exit 0, 2 cases mirrored,
  0 empty fallbacks, 116 s and 91 s. GPU memory per member in the Kaggle inference path (nnUNetPredictor as in
  kaggle_sheet_inference.load_models, 320^3 CT 3978531923, PyTorch capped at 14.5 GiB = a 16 GB GPU after its CUDA
  context; scratch/ft256/mem_member.py): 256^3 stand-in peak allocated 12.96 GiB / reserved 13.38 GiB, 44.4 s, no
  fallback; package 2's 192^3 member 9.19 / 9.89 GiB, 55.1 s; 128^3 member 3.20 / 3.47 GiB, 40.0 s. So package 4 fits
  one 16 GB GPU per shard with about 1 GiB to spare and should not be slower per CT than package 2.
- 21:25 ext106 p1-1205 pulled and verified (laptop copy: sha256sum -c RESULTS.sha256 OK, 279 files). Report-only.
- 23:06 ft786 END 23:04 CET (training exit 0, wise50 ready, SHA-256 ee373b3eaf053660...); ft256 START 23:04:58 CET
  (start_ft256.sh as registered: 3d_fullres_256b1, fold 1, init final128.pth 56f1caa2a7cdcf54, 250 epochs). Package 3
  build started by hand (scratch/ft786/b_ft786.sh, SUFFIX p3; not submitted under the 14:43 rule; ext106 waits for the
  package-4 decision, R8).
- 23:13 ft256 speed: epoch 0 237 s (compile), epochs 1-2 101.9 / 101.8 s (GPU shared with package 3's 9-CT
  prediction); 250 epochs project to about 06:20 CET Sun 6 Dec, post_ft256.sh (automatic, VM waiter) to about 07:15.
  nnU-Net's own validation pseudo Dice (13 CTs of scroll 53997, out of sample for fold 1) 0.573 / 0.554 at epochs 1-2:
  training runs; these numbers decide nothing.
- 23:26 package 3 built (p3-1205, SUFFIX p3; never published): REPLAY MATCH on 2770853879 / 2544642863 (masks differ in
  1.00e-05 / 5.13e-06 of the voxels, Dice 0.999964 / 0.999977), post-processing key a14ee1086b6caec6 = package 1's, models
  and step/mirroring as package 1's, folds 1 and 3. Its scores on those two CTs are in-sample for ft786 (check only).
  Added to scratch/ext106/frozen_packages.txt; its report-only ext106 run waits for the package-4 decision (R8).
- 23:26 ext106 m7only-1204b pulled and verified (279 files OK); records of p1all-1205, p1-1205 and m7only-1204b copied to
  final-repo/as_run/ext106 (copy_ext106.py --write; README names the redaction tokens and the re-attached pull).
- 23:27 overnight chain: VM wait_post_ft256.sh runs post_ft256.sh at "FT256 END"; laptop scratch/ft256/auto_p4.sh waits for
  the R4 verdict and, only on PASS, runs b_p4.sh (pull of prob/p4_ens_tta, merge, same-as-package-2 check, build p4-1206
  with SUFFIX p4). Publishing, the hosted run, the mask check and the submission stay manual (R5, R6).

## 6 Dec 2026
- 06:21 ft256 END: training exit 0 at 06:19:58 CET after 250 epochs (one attempt, no resume; 7 h 15 min from 23:04:58),
  wise50.pth ready (SHA-256 8efc556377b622ef...). post_ft256.sh started automatically at 06:21:02 (R3: prediction of the 22
  validation CTs at 256^3 tiles, fusion with avg5_128_tta, scoring on sheet-wise, hole-filled and raw labels; R4 verdict).
- 07:07 R3/R4 (post_ft256.sh 06:49 CET; ft256/r4_report.txt, copy vm-results/ft256/r4_report.txt): package 4 vs package 2 as
  shipped, 22 validation volumes, official v15, P2's post-processing: sheet-wise labels 0.5322 -> 0.5380, +0.0059 (15 better
  / 7 worse; scroll 53997 +0.0078, 44430 +0.0031; +0.0015 without 1642047701, which alone gains +0.0979; largest loss
  -0.0226 on 3090197578; 0 volumes worse by > 0.05); hole-filled 0.5305 -> 0.5354, +0.0049 (15/7; +0.0005 without
  1642047701); raw 0.5308 -> 0.5367, +0.0059 (14/8). VERDICT R4 PASS (breakage screen; a local gain was not required
  and is not claimed: most of the mean comes from one volume).
- 07:07 R5 so far: auto_p4.sh ran b_p4.sh at 06:51 (pull of prob/p4_ens_tta, 22 volumes, SHA e5936a0f7965d757; choice_p4.json =
  package 2 apart from the 192^3 slot); build p4-1206 (SUFFIX p4) REPLAY MATCH on 3978531923 / 2544642863 with 0 differing
  mask voxels; staged avg5_128 source SHA-256 e08f90c1e9307a34... = package 2's; second member 3d_fullres_256b1, epoch 250,
  source SHA-256 8efc556377b622ef... (ft256 wise50); post-processing key a14ee1086b6caec6 = package 2's; step 0.5,
  mirroring on, weights 0.5/0.5. Next: prepublish check, publish, hosted run, output check, render.
- 07:08 prepublish check OK (0 warnings; dataset and notebook slugs p4 free); publish started (tools/final/publish_kaggle.sh, log logs/publish_p4.out).
- 07:12 published 07:12: dataset seraphimamvrazis/papyrus-surface-inputs-p4 live, notebook seraphimamvrazis/papyrus-surface-detection-p4 v1 pushed (QUEUED).
- 09:07 package 4 re-push hedge (R5's registered p42; as clarification 11 for P1 on 5 Dec 12:22): p4 v1 has been QUEUED since
  07:12 (2 h). Same package re-bound as p42 (stage-p4-1206-p42: payload byte-identical, only the two metadata files
  differ), prepublish check OK (0 warnings); published now while p4 v1 stays queued. Whichever starts first is used;
  package 4 is submitted at most once.
- 09:16 p42 v1 pushed 09:11 (dataset seraphimamvrazis/papyrus-surface-inputs-p42 live); early check_output run; p4 v1 and p42 v1 both QUEUED.
- 09:20 validation outputs (requested at 09:20: masks, metrics, panels for every package): final repo copied to VM final-test-1206/repo (check_env 0 failures; weights-folder warnings only), run_outputs.sh started detached: test_model.sh on p4-1206, p1-1205, p3-1205 (archives checked against handoff.json), then P2/P4 compared with the 6 Dec score caches (tol 0.001). P3 in-sample on all 22.
- 09:29 paper: overview figure tools/pipeline_figure.py -> docs/figures/pipeline.png (facts from Sections 2, 3, 5, 6); testkit.py score accepts the sheet-wise labels.
- 09:45 validation outputs, package 4 (VM test kit, fresh inference from archive 1177d828..., 22 CTs, 1,379 s): official
  v15 hole-filled 0.535443, raw 0.536745. Against its own validation-pipeline scores (post/p4-1206/p4_ens_tta_{closed,raw}):
  mean delta +0.000037 / +0.000036; 42 of 44 comparisons within |delta| <= 0.001; 3978531923 +0.001117 (hole-filled) and
  +0.001085 (raw), TopoScore only (+0.0037; SurfaceDice and VOI within 1e-5): tiny probability differences between the
  validation pipeline and the notebook module change the topology of one volume. Reported as measured; decides nothing
  (R4 used the validation-pipeline scores, which the deployed masks match to +0.00004 on the mean). test_model.sh's own
  comparison against configs/expected_scores.csv (package 1's) fails by design (different models). P2 (p1-1205) started.
- 10:23 Kaggle queue diagnosis: both P4 copies (p4 since 07:12, p42 since 09:11) still QUEUED for a T4. A probe push of a
  third GPU kernel was refused ("Maximum batch GPU session count of 2 reached"): the two queued copies hold the account's
  two batch GPU sessions. A CPU probe with the same pinned image (seraphimamvrazis/queue-probe-pin-cpu, private, no data)
  started within a minute (python 3.13.18; it ended in ERROR only because nvidia-smi is absent on a CPU worker). So the
  pinned environment schedules normally and the wait is Kaggle's T4 queue. No change to P4 or to R5/R6: keep both copies
  queued; the first to complete goes through check_output.sh + render; deadline 18:00 CET.
- 10:47 validation outputs complete (VM final-test-1206; report only, decides nothing). Package 2 (p1-1205): PASS, 44 of
  44 within 0.001 of its deciding validation scores (hole-filled 0.530517, raw 0.530808). Package 3 (p3-1205; archive
  28194a6b...): inference 872 s for the 22 CTs, test 1,500 s; NOT CHECKED by design (trained on all 22, no expected
  scores), in-sample means hole-filled 0.549228, raw 0.550926 (training check, not evidence). finish_outputs.sh installed
  testkit.py cf972b70 (sheet-wise label version) and scored the deployed masks on the sheet-wise labels: package 1
  0.545596 (in-sample on scroll 53997), package 4 0.538087, package 2 0.532171, package 3 0.553062 (in-sample); packages 2
  and 4 match their validation-pipeline means (0.5322, 0.5380) to within 0.0001. Galleries of all four packages tagged
  with each volume's in-sample status (vm-results/galleries1206); error-map grids in final-repo/docs/figures/outputs.
- 11:11 R6 amended (decision of 11:10). Both package-4 copies are still QUEUED for a Kaggle T4 (p4 since 07:12, p42
  since 09:11); no hosted output and no ft256 or package-4 test or ext106 number exists. The cut-off moves from Sun 6 Dec
  18:00 to Mon 7 Dec 12:00 CET, because the deliverables are finalized on the evening of Mon 7 Dec (P2 was scored 6 h 22 min
  after its submission on 5 Dec). R5, R7, R8 and R9 are unchanged: package 4 is submitted at most once, and only after R5
  passes; P1 stays the headline; package 3's and package 4's ext106 runs wait until the decision is logged. If neither copy
  has passed R5 by 12:00 on 7 Dec, package 4 is reported as trained and not submitted, with all numbers. If its private
  score is still pending when the deliverables are finalized, it is added when Kaggle returns it. Watcher:
  scratch/kaggle_check/watch_p4.sh (deadline 7 Dec 12:05, log logs/p4_watch.log).
- 12:02 package 1 from its staged archive (report only, decides nothing). The independent review of the documents found that
  package 1's test of 5 Dec ran from configs/final_choice.json, not from its archive, unlike packages 2, 4 and 3. Rerun on
  the VM (final-test-1206/run_p1_archive.sh, as run_outputs.sh): archive 43c7c986... SHA-256 = handoff.json;
  test_model.sh --choice <archive>: PASS, 44 of 44 within 0.001 of package 1's expected scores; means hole-filled
  0.543275, raw 0.544309 (5 Dec run: 0.543248, 0.544283). Masks against the 5 Dec run: 30-688 voxels differ per volume
  (median 304; 6,825 of 656,932,864 in all; none of the 22 identical). The archive's network weights equal the model
  folders' tensor for tensor (956 tensors per model; the archive drops the training metadata) and its inference module is
  byte-identical (1893cb97...), so the differences are GPU run-to-run. The delivered package-1 outputs stay those of 5 Dec.
- 12:14 Kaggle check while both package-4 copies stay QUEUED (p4 since 07:12, p42 since 09:11): the account's GPU quota
  reads 21,600 s per week with about 980 s used (refresh 12 Dec 00:00 UTC), so quota is not the cause; both notebooks
  request the same machine shape (NvidiaTeslaT4) and pinned image as packages 1 and 2, whose check runs started within
  45 minutes on 5 Dec. The wait is Kaggle's T4 queue. No change to P4, R5 or R6 (cut-off Mon 7 Dec 12:00 CET).

## 7 Dec 2026

- 11:08 P4 SUBMITTED from stage-p4-1206 (R5 complete before the R6 cut-off of 7 Dec, 12:00 CET). The hosted check run of
  seraphimamvrazis/papyrus-surface-detection-p4 v1 left Kaggle's queue on 6 Dec at 20:05 (QUEUED since 07:12) and was
  COMPLETE at 20:11:52 (logs/p4_watch.log). check_output.sh: KAGGLE OUTPUT OK; archive 1177d828... verified (= handoff.json
  and the notebook's baked hash); own models only; mirroring on, step 0.5, for both members (1 of 1 masks with mirroring);
  0 empty fallbacks; 233.4 s per volume (R5 limit 380 s); 2 GPUs, 2 shards; projected 242 min for 120 volumes. Mask
  320^3 uint8 [0, 1], foreground 0.0760, rendered (kaggle/render-1206/p4_v1_1407735.png) and checked by eye: thin
  sheet-following surfaces in all three planes, no empty or blocky region. The other R5 items hold since 6 Dec 07:08
  (avg5_128 byte-identical, post-processing key equal to package 2's, REPLAY MATCH on 2 validation volumes, prepublish
  check OK). p4 v1 is submitted once now (the fourth late submission of 5 Dec 19:20; the kit's guard is set to 3
  submissions: packages 1, 2 and 4). p42 v1 (same archive) is still QUEUED and is not used. P1 stays the headline (R7);
  P4 is reported whatever it scores; its external check and package 3's start after this entry (R8).
- 11:09 P4 submitted: Kaggle submission 59487756 (seraphimamvrazis/papyrus-surface-detection-p4 v1, 10:09 UTC); score pending.
- 14:23 ext106 (R8, report-only): runs p4-1206 and p3-1205, started 11:09 after the package-4 submission, are complete
  (STATUS complete; RESULTS.sha256 verified on the VM and on the laptop copy; 0 empty fallbacks, mirroring on all 106
  volumes). Mean v15 over the 106 organiser volumes, raw / hole-filled labels: p4-1206 0.605214 / 0.607277, p3-1205
  0.606357 / 0.609399 (p1all-1205 0.606427 / 0.609741, p1-1205 0.605414 / 0.608591, m7only-1204b 0.605036 / 0.606375).
  Package 4 minus package 2: -0.00020 raw, -0.00131 hole-filled; package 3 minus package 1: -0.00007 raw, -0.00034
  hole-filled. These volumes are very likely the hidden test volumes (correction of 5 Dec, 20:53), so the numbers are not
  independent of the Kaggle scores; they decide nothing and are reported in Section 9.4 as they are. Copied with the
  repository's redactions (copy_ext106.py, five runs) and collected (collect_metrics.py -> delivery-stage/metrics and
  docs/figures/outputs). Package 4's Kaggle score is still pending.
- 14:23 documents: the confirmed findings of the 7 Dec review of the final texts were fixed at 13:22 (white paper 3.1,
  5.6, 9.5 and limitations; dated notes in docs/claims.md after the 12:01 addendum, Sections 1-6 unchanged; README build
  notes for the figures and for package 4's merge; talk notes, slide 12, TESTING.md, configs/postprocess/README.md;
  overview figure re-rendered). Tests 53 passed, 5 skipped; scan clean.
- 15:26 documents: a second review of the texts changed since 13:22 (claims and log copy, paper, repository documents,
  delivery README, email; every finding re-checked independently) led to these corrections. Paper 5.6: the label switch
  of 12:14 came after nine arms had hole-filled scores, none passing (not two). 9.4: the M7 row ran the x15 yardstick
  without mirroring (row label and paragraph corrected); the claims.md Section 5 sentences follow the table. 9.6: package 4
  changes the training patch and the inference tile together, and arm C (tile only) moved validation by the same +0.0059.
  9.5: 68 shared-GPU epochs at 169 s (external checks of packages 1 and 2) and 21 at 107 s (M7 reference run). 5.6:
  package 2 built 04:30, published 04:33. README: package-4 merge arguments, paper build date; as_run heading dates; talk
  notes (slide 13 bullets, slide 16 tile caveat); email (credits, caveats, label versions, worker count). Rehearsals of
  the pending, submitted and error outcomes pass again. Delivery rehearsal from a sandbox: build 29 min (24 GB, 1,597
  files), VM sync 5 min (817 files uploaded, 187 copied on the VM, every SHA-256 verified there); both rehearsal folders
  deleted.
- 18:01 P4 SCORE public 0.57435, private 0.61387 (Kaggle CLI at 17:16: 59487756 COMPLETE, public 0.57435, private
  0.61387). Rank equivalent 11 of 1,391 (10 rows of the private leaderboard score above 0.61387), the same as package
  1's. Package 4 minus package 2: +0.00117; package 4 minus package 1: +0.00019; both inside the 0.004 run-to-run band.
  Package 1 remains the pre-declared headline (addendum of 5 December, 20:53; docs/claims.md, Section 4.5). After the
  score was known and before any document was filled, the wording for a package 4 above package 1 was completed and
  then reviewed independently (every finding re-checked): each sentence that says package 4 scored higher gives the
  difference and the band; the abstract, Section 9.3, the README claim paragraph and the delivery README name package 4
  after package 2 in the wording of docs/claims.md, Section 4.5 (its higher score said in the following sentence,
  without promoting it); Section 9.6 says "rank equivalent" for package 1 and states the comparison right after the
  score; the abstract no longer calls package 4's +0.0049 on the validation volumes a gain; the slide note gives both
  differences with the band and fits slide 18; the email says that package 4 was registered and submitted after the
  private scores of packages 1 and 2 were known, and that its validation result is a breakage screen. Rehearsed on a
  copy first: PDFs built, manifest 0 differences, no placeholders, scan clean, tests 53 passed and 5 skipped.
