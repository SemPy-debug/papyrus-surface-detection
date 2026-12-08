# Post-processing configurations

Each file is a frozen `PostConfig` (`nnunet_comparison/sheet_postprocess.py`) applied to a foreground probability
volume: hysteresis seeds at `t_high` grown into voxels above `t_low`, removal of 26-connected components below
`min_size`, `median_iter` passes of a 3×3×3 majority filter (keep a voxel if at least `median_k` = 14 of 27 are set),
the 1st-place 2×2×2 plug table (`lut_plug`) or the 6-neighbour plug (`plug6`), and a final dust removal
(`dust_after`). Keys left out take the `PostConfig` defaults.

| File | Steps | Used for |
|---|---|---|
| `m7_med15_lut_d2k.json` | 0.5 / 0.3, dust 2000, majority ×15, plug table, final dust 2000 | the fixed configuration of every candidate comparison ("x15") and of the decision rules |
| `m7_med6_lut_d2k.json` | as above with majority ×6 | second configuration of the decision gates ("x6"); monitor line EVAL2 |
| `m7_med9_lut_d2k.json` | as above with majority ×9 | equal in effect to the configuration tuned (grid v5) on the EMA epoch-2800 weights, on both label versions; the frozen post-processing of all four packages (score-cache key `a14ee1086b6caec6`) |
| `m7_best_cfg.json` | 0.5 / 0.3, dust 2000, 6-neighbour plug | monitor line EVAL |

The names start with `m7_` because these configurations were first tuned on the public M7 model's validation
probabilities; they hold no model weights. The post-processing of the final packages is tuned on the final
candidate's validation probabilities (`tune_postprocess`, grid v5 or v6, robust paired rule) and stored with the
package recipe. All four packages use the same configuration (packages 3 and 4 reuse it unchanged), identical to `m7_med9_lut_d2k.json` (score-cache key `a14ee1086b6caec6`; on the hole-filled labels grid v6 accepted no toggle on the final candidate's validation probabilities), stored as the `postprocess` field of `configs/final_choice.json`.
