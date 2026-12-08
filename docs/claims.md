# Claim wording for the Kaggle late submissions

Written on 4 December 2026, before any submission or score, so that the wording cannot be bent to fit the result. The sentence chosen here goes, unchanged, into the white paper (abstract and Section 9.3), the README, the results slide and the Kaggle notebook description. Fill in only the marked values.

## 1. Fixed facts

- The competition closed on 27 February 2026. The final private leaderboard has 1,391 teams (snapshot downloaded on 4 December 2026 from <https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/leaderboard>, one row per team; repository copy without team names: `docs/evidence/private_leaderboard_2026-12-04.csv`).
- 1st place: Vesuvius Team, private score 0.62702, with an ensemble of four nnU-Nets. Their write-up reports 0.596 for the ensemble alone and 0.627 after their post-processing.
- Late submissions are scored on the same private part of the hidden test set, but they are not ranked and do not change the standings (Kaggle staff: <https://www.kaggle.com/discussions/general/39808> and <https://www.kaggle.com/general/47251>).
- We make at most two submissions and report both, whatever their scores. Package 1 is the pre-declared primary result; package 2 never replaces it as the headline, even if it scores higher.
- Package 2's content is frozen before package 1's private score is visible. If that was not possible, the paper says so.

### Addendum of 5 December 2026 (written at 17:50 CET, before either private score was known)

The text above is unchanged. Package 3, package 1 with its 192³ member retrained on all 786 public volumes (white paper, Section 9.5), may be submitted as a third late submission. Its rule was registered on 5 December at 14:43 (`docs/decision_log.md`), before either private score was known: package 3 is submitted only if package 1's private score exceeds package 2's by more than 0.004, the run-to-run band of Section 4. This departs from the limit of two submissions above, and the decision depends on both private scores. If package 3 is submitted, it is reported with its score as a submission made after the first two scores were known, and it never replaces package 1 as the headline (Section 4.5). If it is not submitted, the paper says so and gives the difference that decided it.

### Addendum of 5 December 2026 (written at 20:53 CET, after the private scores of packages 1 and 2 were known)

The text above is unchanged. Package 1 scored 0.61368 and package 2 0.61270 on the private leaderboard; package 3 was not submitted (P1 − P2 = +0.00098, not above 0.004). With one further submission approved on 5 December, 19:20, package 4 may be submitted: package 2 with its 192³ member replaced by a 256³-patch fine-tune of the same recipe (ft256), under the rule registered in the decision log at 20:53, before the new model existed. It is one pre-registered measurement on the hidden test, not a selection among variants; its local validation is a breakage screen and is not required to show a gain, because the validation scrolls are out-of-distribution for most of the test. Package 1 remains the pre-declared headline. Package 4 is reported whatever it scores, with the statement that it was submitted after the private scores of packages 1 and 2 were known and with its local validation result, using the wording of Section 4.5.

### Addendum of 7 December 2026 (written at 12:01 CET, after package 4 was submitted and before its score was known)

The text above is unchanged. The rule of 20:53 set package 4's cut-off at 6 December, 18:00 CET: it would be submitted only after a complete hosted check run on Kaggle, and otherwise reported as trained and not submitted. On 6 December at 11:11, before any hosted output, test result or external-check number for package 4 existed, the cut-off was moved to 7 December, 12:00 CET, because both queued copies of the check run were still waiting for a Kaggle GPU; nothing else in the rule changed (`docs/decision_log.md`). The check run completed on 6 December at 20:11 CET, package 4 passed the technical checks, and it was submitted on 7 December at 11:09 CET (submission 59487756). Package 1 remains the headline; package 4 is reported whatever it scores.

### Notes of 7 December 2026 (written at 13:22 CET, after package 4 was submitted and before its score was known)

These notes change nothing above; they complete the record.

- In the addendum of 12:01, as in the decision log's entry of 6 December, 11:11, "test result" means a score on Kaggle's hidden test set. When the cut-off was moved, package 4's local results on the 22 validation volumes already existed: its breakage-screen verdict (R4 PASS, 07:07 CET) and its test-kit run (`docs/TESTING.md`; 09:43 CET, FAIL on one volume by 0.0011, all of it in TopoScore). Neither concerns the hidden test; the move changed only the deadline.
- Section 7 asks for a screenshot of the submissions page: none was kept. The public and private scores were read with the Kaggle command-line client (`docs/decision_log.md`, 5 December, from 19:11; `docs/figures/outputs/kaggle_submissions.csv`). Package 2's content was frozen before package 1's private score was visible: it was built at 04:30 and published at 04:33 CET on 5 December and submitted at 14:00 CET (13:00 UTC); package 1's private score first appeared at 19:11 CET.
- The two notes headed 18:02 (Sections 5 and 8) were reworded at 18:26 CET on 5 December, still before either private score was known; the Section 5 note's last sentence, on the abstract, was added then (`docs/decision_log.md`, 5 December, 18:26).
- Section 3's description of package 1's 192³ member was reworded on 5 December at about 11:16 CET, before either package was submitted, from "all 770 labelled volumes" to the present wording, which names the 16 volumes left out; "labelled volume" there means one of the 786 public training volumes (the 106 labelled organiser volumes are not among them). No rule, Section 4 wording or number changed.

## 2. Rank equivalents

Rank equivalent of a private score P = 1 + the number of teams on the final private leaderboard whose score is strictly higher than P. Teams with equal scores share a rank. Percentile = rank equivalent / 1,391.

| Rank | Private score at this rank | Meaning for a late score P |
| --- | --- | --- |
| 1 | 0.62702 | P ≥ 0.62702: rank equivalent 1, at or above the winner's score (wording in Section 4.1) |
| 2 | 0.62250 | |
| 3 | 0.62090 | |
| 5 | 0.61941 | |
| 10 | 0.61490 | P ≥ 0.61490: top 10 |
| 20 | 0.60859 | |
| 25 | 0.60730 | |
| 50 | 0.59806 | P ≥ 0.59806: top 50 |
| 75 | 0.59171 | |
| 100 | 0.58534 | P ≥ 0.58534: top 100 |
| 150 | 0.57789 | |
| 200 | 0.57216 | P ≥ 0.57216: top 200 |
| 250 | 0.56757 | |
| 300 | 0.56697 | |
| 500 | 0.56159 | |
| 700 | 0.56061 | |
| 1,000 | 0.45371 | |

The rounded cut-offs 0.6149 (rank 10), 0.598 (rank 50), 0.585 (rank 100) and 0.572 (rank 200) are approximate: a score of exactly 0.598 ranks 54th, 0.585 ranks 103rd and 0.572 ranks 202nd. Use the five-decimal values above. Teams at or above a score: 0.620: 3; 0.610: 15; 0.600: 43; 0.590: 83; 0.580: 121; 0.570: 236; 0.560: 700.

Example: P = 0.6000 has 43 teams above it, so its rank equivalent is 44 (top 3.2%).

## 3. Definitions used in every claim

- **Package 1, "our own model".** Network weights trained by us only, starting from the public OpenMind MAE encoder (CC-BY-4.0); our inference code; our post-processing, which contains the 1st-place team's 2×2×2 plug lookup table (Apache-2.0, credited). The post-processing family was first screened on M7's probabilities and then re-selected on our own model's validation predictions. No M7 weights or M7 predictions are used at test time. Model: an equal-weight ensemble of two self-trained ResEnc-L nnU-Nets (128³ and 192³ patches); its 192³ member (ft192all) was retrained after the selection on 770 volumes (every labelled volume except the 16 of scroll 44430), including the 13 validation volumes of scroll 53997.
- **Package 2.** As fixed on 5 December: (b), a second own-model variant: package 1's ensemble with the 192³ member ft192, which was trained without the 22 validation volumes. Either (a) the credited fusion: M7 (weight 0.7) with package 1's model (weight 0.3), probability mean, post-processing tuned on the fused validation probabilities, where M7 is in-sample; or (b) a second own-model variant, for which the package-1 wording of Section 4.1 or 4.2 applies, with the variant named.
- **Post-competition knowledge.** Both packages were built after the competition closed. By then the winners' and other teams' write-ups, the plug lookup table and the M7 checkpoint were public. The ranked teams did not have them.
- **Noise band.** On our validation set the per-volume standard deviation of paired seed differences is 0.018–0.021. With roughly 100 private test volumes (our assumption; Kaggle does not publish the split), two training runs of the same recipe can differ on the private board by about 0.002 (one standard error). A difference of less than 0.004 from the 1st-place score is therefore reported as "level with", never as a win or a loss.

## 4. Wording for each outcome

P1 and P2 are the private scores as Kaggle displays them (five decimals); R1 and R2 their rank equivalents; Q1 and Q2 the percentiles.

### 4.1 Package 1 at or above 0.62702

- **P1 ≥ 0.63102 (clear margin):** "Our own model, an equal-weight ensemble of two self-trained ResEnc-L nnU-Nets (128³ and 192³ patches), scored P1 on the private leaderboard as a late submission, above the 1st-place score of 0.62702. Late submissions are not ranked, and ours was made after the competition with knowledge the ranked teams did not have, including the 1st-place team's plug lookup table, which our post-processing uses (credited). The encoder was initialised from the public OpenMind MAE checkpoint."
- **0.62702 ≤ P1 < 0.63102 (narrow margin):** "Our own model, an equal-weight ensemble of two self-trained ResEnc-L nnU-Nets (128³ and 192³ patches), scored P1 on the private leaderboard as a late submission, level with the 1st-place score of 0.62702 (the difference is within the run-to-run noise we measured). Late submissions are not ranked, and ours was made after the competition with knowledge the ranked teams did not have, including the 1st-place team's plug lookup table, which our post-processing uses (credited). The encoder was initialised from the public OpenMind MAE checkpoint."

### 4.2 Package 1 below 0.62702

- **0.62302 < P1 < 0.62702:** "Our own model, an equal-weight ensemble of two self-trained ResEnc-L nnU-Nets (128³ and 192³ patches), scored P1 on the private leaderboard as a late submission, level with the 1st-place score of 0.62702 (within the run-to-run noise we measured) and equivalent to rank R1 of 1,391. Late submissions are not ranked, and ours was made after the competition with knowledge the ranked teams did not have, including the 1st-place team's plug lookup table, which our post-processing uses (credited)."
- **P1 ≤ 0.62302:** "Our own model, an equal-weight ensemble of two self-trained ResEnc-L nnU-Nets (128³ and 192³ patches), scored P1 on the private leaderboard as a late submission. On the final leaderboard of 1,391 teams this score is equivalent to rank R1 (top Q1%); late submissions are not ranked, and ours was made after the competition with knowledge the ranked teams did not have, including the 1st-place team's plug lookup table, which our post-processing uses (credited). The 1st-place score is 0.62702."

### 4.3 Package 2 (credited fusion with M7) at or above 0.62702

*Does not apply: package 2 is the second own-model variant (Section 3); the text below is kept as fixed before the scores.*

"A credited fusion of the 1st-place team's public M7 checkpoint (weight 0.7) with our own model (weight 0.3) scored P2 on the private leaderboard as a late submission, [above | level with] the 1st-place score of 0.62702. M7 is the winners' own model, so this is not our model's result and not a win over the winners. M7 alone was not submitted, so the test set does not tell how much our model adds; on our validation volumes, where M7 is in-sample, the fusion scored [not scored] and M7 alone [not scored] (development test with our epoch-2,800 weights: 0.6704 against 0.6763 with 15 majority passes)." Always state package 1's score in the same paragraph.

Use "above" only if P2 ≥ 0.63102, "level with" otherwise.

### 4.4 Package 2 (credited fusion with M7) below 0.62702

*Does not apply: package 2 is the second own-model variant (Section 3); the text below is kept as fixed before the scores.*

"A credited fusion of the 1st-place team's public M7 checkpoint (weight 0.7) with our own model (weight 0.3) scored P2 on the private leaderboard as a late submission (equivalent to rank R2 of 1,391; late submissions are not ranked). M7 alone was not submitted, so this score measures neither M7 nor our model separately." Always state package 1's score in the same paragraph.

### 4.5 If package 2 is a second own-model variant

Use Section 4.1 or 4.2 for each package and name the variant, for example: "A second variant of our own model, [variant], scored P2 (rank equivalent R2)." The headline stays package 1, as declared in advance; if package 2 scored higher, say so in the following sentence without promoting it.

## 5. Sentences required wherever a score is quoted

- "Late submission, made after the competition closed; not ranked."
- "The post-processing contains the 1st-place team's 2×2×2 plug lookup table (Apache-2.0), credited."
- "The encoder was initialised from the OpenMind MAE checkpoint (CC-BY-4.0)."
- For package 2 (fusion): "Contains the 1st-place team's public M7 checkpoint (Apache-2.0)."
- For validation numbers: "22 held-out volumes of scrolls 53997 and 44430; M7 was trained on them."

### Addendum of 5 December 2026 (written at 18:02 CET, before either private score was known)

The wordings of Section 4 are unchanged. The two wordings of Section 4.2, unlike those of Section 4.1, do not contain the encoder sentence. Wherever a Section 4 wording is used, the first three sentences of Section 5 above follow it, so that the plug-table sentence and the encoder sentence with its licence (CC-BY-4.0) stand next to every quoted score. In the abstract, where the wording opens the results item, only the sentence it lacks follows it (for Section 4.2, the encoder sentence), because the wording itself already states the late submission and the plug-table credit.

## 6. Phrases never to use

About our own submissions (naming the actual winners as "the winning team" stays allowed):

- "won", "winning", "first place", "beat the winners" or "beat the 1st-place team", "state of the art".
- "finished N-th", "placed N-th", "top-N finish": write "equivalent to rank N" instead.
- "our ensemble" for the fusion with M7 without "credited" and "M7"; any claim that the fusion is independent work.
- Any claim about M7 alone on the test set (it was not submitted).
- A headline built from the better of the two submissions.
- "validated on unseen data" for M7 or the fusion: M7 was trained on all our validation volumes.

## 7. Evidence to record for each submission

- Submission ID, date and time (UTC), notebook slug and version, the private input's version and SHA-256, the submission message.
- Public and private score as displayed, with a screenshot of the submissions page showing both.
- The package's choice JSON and post-processing configuration, and the replay check against the validation cache.
- The leaderboard snapshot used for the rank equivalents.
- Whether package 2's content was frozen before package 1's private score was visible.

| Package | Submission ID | Notebook version | Submitted (UTC) | Public | Private | Rank equivalent | Wording used |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 59388870 | `seraphimamvrazis/papyrus-surface-detection-p1all2` v1 | 2026-12-05 11:35 UTC | 0.58107 | 0.61368 | 11 (top 0.8%) | Section 4.2, P1 <= 0.62302 |
| 2 | 59391908 | `seraphimamvrazis/papyrus-surface-detection-p1f` v1 | 2026-12-05 13:00 UTC | 0.57989 | 0.61270 | 13 (top 0.9%) | Section 4.5 (second own-model variant) |
| 3 (addendum, Section 1) | not submitted: P1 − P2 = 0.61368 − 0.61270 = +0.00098, not above 0.004 (rule of 5 December, 14:43) | – | – | – | – | – | – |
| 4 (addendum of 20:53, Section 1) | 59487756 | `seraphimamvrazis/papyrus-surface-detection-p4` v1 | 2026-12-07 10:09 UTC | 0.57435 | 0.61387 | 11 (top 0.8%) | Section 4.5 (P4 − P2 = +0.00117) |

## 8. Credits and licences (paste-ready)

- nnU-Net v2, Isensee et al. (Apache-2.0): <https://github.com/MIC-DKFZ/nnUNet>
- OpenMind / SSL3D MAE ResEnc-L checkpoint, Wald, Ulrich et al. (CC-BY-4.0): <https://huggingface.co/MIC-DKFZ/SSL3D-checkpoints>
- 1st-place 2×2×2 plug lookup table, Vesuvius Team (T. Li, OzanM., Y. Wang, PaulG.), from their public Kaggle notebook (Apache-2.0): <https://www.kaggle.com/code/tonylica/nnunet-4-model-7-5-2-1-final-submit-so-long?scriptVersionId=300373304>
- M7 checkpoint, the nnU-Net component of the 1st-place solution (Apache-2.0), only where it is used (reference, screening, package 2): <https://huggingface.co/scrollprize/surface_m7_nnunet>
- Competition data: Vesuvius Challenge and EduceLab-Scrolls, under the competition rules and the data terms <https://dl.ash2txt.org/LICENSE.txt>
- Metric: the organisers' v15 scorer (MIT) with Betti-Matching-3D (MIT): <https://www.kaggle.com/datasets/sohier/vesuvius-metric-resources/versions/15>

### Addendum of 5 December 2026 (written at 18:02 CET, before either private score was known)

The list above is unchanged. Its M7 line names package 2 and is out of date: package 2 is the second own-model variant (Section 3), and the credited fusion with M7 was prepared but not submitted, so M7 is in no submitted package. Paste that line as: "M7 checkpoint, the nnU-Net component of the 1st-place solution (Apache-2.0), only where it is used (reference, screening, the unsubmitted fused package): <https://huggingface.co/scrollprize/surface_m7_nnunet>"
