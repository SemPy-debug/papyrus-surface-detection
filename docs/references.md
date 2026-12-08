# References and credits

This list is the source of the numbered references in `docs/whitepaper.md`; the two must stay identical in numbering and content. Each entry says what we use it for and where the paper cites it. Licences are given for every external item whose code, weights or data we use.

## Numbered references

1. **Kaggle. *Vesuvius Challenge – Surface Detection*** (competition, closed 27 February 2026).
   - <https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection>
   - Final private leaderboard (1,391 teams; snapshot of 4 December 2026 used for rank equivalents): <https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/leaderboard>
   - Kaggle's policy on late submissions (scored privately, not ranked): <https://www.kaggle.com/discussions/general/39808> and <https://www.kaggle.com/general/47251>
   - Use: task, data, leaderboard, late-submission rules. Cited in the abstract and Sections 2.1, 9.3, Credits; `docs/claims.md`.
2. **Vesuvius Challenge metric resources, version 15.** <https://www.kaggle.com/datasets/sohier/vesuvius-metric-resources/versions/15>
   - Contains the organisers' scorer, topological-metrics-kaggle by G. Angelotti (MIT licence), with Betti-Matching-3D by N. Stucki (MIT licence) as a submodule.
   - Use: every score in the paper; called through `scrollsurf/evaluate.py`. Cited in the abstract and Sections 1 and Credits.
3. **Competition organisers and participants. Re-issued hidden test labels without porous holes.** Competition discussions:
   - <https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/discussion/671160>: the issue, raised by participants; the 3×3×3 binary closing used for our hole-filled labels was proposed there by participants (comments 3399990 and 3404221), not by the organisers.
   - <https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/discussion/672634>: the organisers' announcement of the test-set fix and rescore (9 February 2026).
   - <https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/discussion/672996>: the organisers' description of the fix (12 February 2026, comment 3405125): automated detection of regions with anomalous Betti numbers, automated filling of small cavities, tunnels filled automatically where not disrupting and otherwise closed first and then filled, other anomalies fixed by hand, minimal number of changed voxels.
   - Use: reason for the hole-filled and the sheet-wise validation labels and for ft192c. Cited in the abstract and Section 2.2.
4. **S. Parsons, C. S. Parker, C. Chapman, M. Hayashida, W. B. Seales. EduceLab-Scrolls: verifiable recovery of text from Herculaneum papyri using X-ray CT.** arXiv:2304.02084, 2023. <https://arxiv.org/abs/2304.02084>
   - Data terms of the Vesuvius Challenge data: <https://dl.ash2txt.org/LICENSE.txt>
   - Use: data attribution. Cited in Section 2.1 and Credits.
5. **F. Isensee, P. F. Jaeger, S. A. A. Kohl, J. Petersen, K. H. Maier-Hein. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.** *Nature Methods* 18, 203–211, 2021. <https://doi.org/10.1038/s41592-020-01008-z>
   - With: F. Isensee, T. Wald, C. Ulrich et al. nnU-Net revisited: a call for rigorous validation in 3D medical image segmentation. MICCAI 2024. <https://arxiv.org/abs/2404.09556> (source of the ResEnc-L preset).
   - Code (Apache-2.0): <https://github.com/MIC-DKFZ/nnUNet>; we use nnunetv2 2.8.1.
   - Use: framework, ResEnc-L architecture, trainer base class, predictor. Cited in the abstract and Sections 3.1, Credits.
6. **T. Wald, C. Ulrich et al. Revisiting MAE pre-training for 3D medical image segmentation.** CVPR 2025. <https://openaccess.thecvf.com/content/CVPR2025/html/Wald_Revisiting_MAE_Pre-training_for_3D_Medical_Image_Segmentation_CVPR_2025_paper.html> (also arXiv:2410.23132)
   - Use: evidence that an MAE-pretrained ResEnc-L fine-tunes faster than random initialisation. Cited in the abstract and Sections 3.2, Credits.
7. **T. Wald, C. Ulrich et al. An OpenMind for 3D medical vision self-supervised learning.** ICCV 2025. <https://arxiv.org/abs/2412.17041>
   - Checkpoints (CC-BY-4.0): <https://huggingface.co/MIC-DKFZ/SSL3D-checkpoints>
   - File used: <https://huggingface.co/MIC-DKFZ/SSL3D-checkpoints/resolve/main/ResEnc-L/DKFZ_MAE/DKFZ_MAE_ResEncL.pth> (all 448 encoder tensors loaded).
   - Use: initialisation of our encoder. CC-BY-4.0 requires attribution, given in the paper, README and `docs/claims.md`. Cited in the abstract and Sections 3.2, Credits.
8. **N. Stucki, J. C. Paetzold, S. Shit, B. Menze, U. Bauer. Topologically faithful image segmentation via induced matching of persistence barcodes.** ICML 2023, PMLR 202. <https://proceedings.mlr.press/v202/stucki23a.html>
   - With: N. Stucki, V. Bürgin, J. C. Paetzold, U. Bauer. Efficient Betti matching enables topology-aware 3D segmentation via persistent homology. arXiv:2407.04683, 2024. <https://arxiv.org/abs/2407.04683>; code (MIT): <https://github.com/nstucki/Betti-Matching-3D>
   - Use: TopoScore of the metric; next step (Betti-matching loss). Cited in Sections 1, 8 and Credits.
9. **S. Nikolov, S. Blackwell et al. Clinically applicable segmentation of head and neck anatomy for radiotherapy: deep learning algorithm development and validation study.** *Journal of Medical Internet Research* 23(7), e26151, 2021. <https://doi.org/10.2196/26151> (also arXiv:1809.04430)
   - Use: Surface Dice term of the metric. Cited in Section 1.
10. **M. Meilă. Comparing clusterings — an information based distance.** *Journal of Multivariate Analysis* 98(5), 873–895, 2007. <https://doi.org/10.1016/j.jmva.2006.11.013>
    - Use: VOI term of the metric. Cited in Section 1.
11. **Y. Kirchhoff, M. R. Rokuss et al. Skeleton Recall Loss for connectivity conserving and resource efficient segmentation of thin tubular structures.** ECCV 2024. <https://arxiv.org/abs/2404.03010>
    - Use: the Skeleton Recall pilot (negative result) and a next step. Cited in Sections 7 and 8.
12. **Vesuvius Team (T. Li, OzanM., Y. Wang, PaulG.). 1st-place solution for the Vesuvius Challenge – Surface Detection.** Kaggle write-up, 2026. <https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/1st-place-solution-for-the-vesuvius-challenge-su>
    - Public inference notebook with the 2×2×2 plug lookup table (version 2; Apache-2.0, Kaggle's default notebook licence): <https://www.kaggle.com/code/tonylica/nnunet-4-model-7-5-2-1-final-submit-so-long?scriptVersionId=300373304>
    - Use: the plug lookup table, reproduced in `nnunet_comparison/plug_lut.py` (function `create_plug_lut`) and used in the x15 and x6 yardsticks (Section 2.4) and in the frozen post-processing of every package; the 4,000-epoch budget, the 250-epoch fine-tunes at 192³ and 256³, the ensemble weights and the post-processing ablation quoted in the paper. Cited in the abstract and Sections 3.4, 5.1, 5.2, 5.6, 9.3, Credits; `docs/claims.md`.
13. **Vesuvius Challenge. surface_m7_nnunet: the nnU-Net component ("m7") of the 1st-place solution** (Apache-2.0), revision cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20. <https://huggingface.co/scrollprize/surface_m7_nnunet>
    - The model card asks users to credit the original authors (the 1st-place team). Its checkpoint records nnU-Net fold 'all' (all 786 public volumes).
    - Use: reference model, post-processing screening and a credited fused package that was prepared but not submitted (Section 6.4); never part of any submitted package. Cited in Sections 2.3, Credits; `docs/claims.md`.
14. **Other solution write-ups.**
    - 2nd place (M. Heuser and D. Nguyen): <https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/2nd-place-solution-vesuvius-challenge-a-postproc>
    - 2nd-place notebooks (Apache-2.0, Kaggle's default notebook licence): "Interference with global interpolation", version 300668972, <https://www.kaggle.com/code/mariusheuser/interference-with-global-interpolation?scriptVersionId=300668972>; "local interpolation interference", kernel 110837702, <https://www.kaggle.com/code/mariusheuser/local-interpolation-interference>
    - 7th place (training labels processed like the hole-free test labels): <https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/discussion/679251>
    - 3rd place (trained with 128³ patches, inferred with 192³ tiles): <https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/discussion/679236>
    - 5th place (trained on 160³ crops, inferred whole 320³ volumes): <https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/discussion/679360>
    - 9th place (per-octant removal of small pieces, Gaussian smoothing of the mask): <https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/discussion/679241>
    - Use: the hole-filling motivation (Section 2.2), ideas credited by placing in Sections 5.2 and 5.6; the 2nd-place sheet interpolation, run from pinned copies of the two notebooks in the tests of Sections 5.5 and 5.6 and never part of a submitted package. Cited in Sections 2.2, 5.6 and Credits.
15. **B. T. Polyak, A. B. Juditsky. Acceleration of stochastic approximation by averaging.** *SIAM Journal on Control and Optimization* 30(4), 838–855, 1992. <https://doi.org/10.1137/0330046>
    - With: M. Wortsman, G. Ilharco, J. W. Kim et al. Robust fine-tuning of zero-shot models (WiSE-FT). CVPR 2022. <https://arxiv.org/abs/2109.01903>
    - Use: weight averaging behind the EMA and the snapshot averages; the halfway weight interpolation candidate. Cited in Sections 3.1 and 3.5.
16. **Competition organisers. Reply on predicted sheets that extend into unlabelled regions** (7 December 2025, comment 3365715): "One way to mitigate it could be outputting thinner predictions, so that they will less likely bleed out of a possible ignore region." <https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/discussion/653482>
    - Use: motivation for the thinning candidates (ridge thinning, homotopic peel). Cited in Section 5.6.
17. **G. Bertrand, G. Malandain. A new characterization of three-dimensional simple points.** *Pattern Recognition Letters* 15(2), 169–175, 1994. <https://doi.org/10.1016/0167-8655(94)90046-9>
    - Use: topological numbers behind the simple-point table of the homotopic peel. Cited in Section 5.6.

## External items and their licences

| Item | Licence | Where used |
| --- | --- | --- |
| nnU-Net v2 code [5] | Apache-2.0 | training, inference, Kaggle notebook |
| OpenMind / SSL3D MAE ResEnc-L checkpoint [7] | CC-BY-4.0 | encoder initialisation of every model we trained |
| 1st-place plug lookup table [12] | Apache-2.0 (Kaggle notebook default) | `nnunet_comparison/plug_lut.py`, the x15 and x6 yardsticks and the post-processing of every package |
| M7 checkpoint [13] | Apache-2.0 | reference, screening, a fused package that was prepared but not submitted; in no submitted package |
| 2nd-place sheet-interpolation notebooks [14] | Apache-2.0 (Kaggle notebook default) | tests in Sections 5.5 and 5.6 only, from pinned copies; in no submitted package |
| Metric code [2] and Betti-Matching-3D [8] | MIT | all scores |
| Competition data [1, 4] | competition rules and data terms (<https://dl.ash2txt.org/LICENSE.txt>) | training and validation |

## Notes

- Placings named in Section 5.2 of the paper (4th, 9th, 10th, 12th, 13th and 18th place) refer to those teams' public write-ups and discussions on the competition page [1]; they are credited by placing and not listed individually.
- Results tables and the claim wording do not cite unpublished sources; every measured number in the paper comes from our own logged runs and the official scorer.
