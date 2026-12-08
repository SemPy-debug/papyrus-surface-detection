# Visual review gallery

22 volumes, sorted by official v15 (best first); 'median' marks the median scored volume (for an even number of scored volumes, the better of the two middle ones). Precision and recall are per volume, on voxels of the scored region, after post-processing. TopoScore counts are predicted/true per dimension (components b0, tunnels b1, cavities b2).

The 13 volumes of scroll 53997 are in-sample for package 1's 192³ member, which was trained on them; only the 9 volumes of scroll 44430 are unseen by package 1. M7, shown in the comparison panels, was trained on all 22.

Legend: #2dc6c6 surface; correct (error map); #ed7342 extra (false positive); #ffcc47 missed (false negative); #83739d unlabelled, not scored; #c1b9ce predicted in unlabelled region

| rank | volume | scroll | labels | v15 | TopoScore | SurfaceDice | VOI | b0 p/t | b1 p/t | b2 p/t | precision | recall | panel | comparison |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 1642047701 | 53997 | raw | 0.8619 | 1.000 | 0.971 | 0.635 | 8/8 | 0/0 | 0/0 | 0.660 | 0.832 | [png (thumbnail)](thumbs/1642047701.jpg) | [M7 (thumbnail)](thumbs/1642047701_vs_M7.jpg) |
| 2 | 3090197578 | 53997 | raw | 0.8305 | 1.000 | 0.943 | 0.572 | 11/11 | 0/0 | 0/0 | 0.592 | 0.749 | [png (thumbnail)](thumbs/3090197578.jpg) | [M7 (thumbnail)](thumbs/3090197578_vs_M7.jpg) |
| 3 | 2813533679 | 53997 | raw | 0.6560 | 0.517 | 0.895 | 0.536 | 38/37 | 3/0 | 0/0 | 0.545 | 0.784 | [png (thumbnail)](thumbs/2813533679.jpg) | [M7 (thumbnail)](thumbs/2813533679_vs_M7.jpg) |
| 4 | 3545147380 | 44430 | raw | 0.6255 | 0.401 | 0.892 | 0.552 | 20/18 | 7/1 | 0/0 | 0.503 | 0.622 | [png (thumbnail)](thumbs/3545147380.jpg) | [M7 (thumbnail)](thumbs/3545147380_vs_M7.jpg) |
| 5 | 948300397 | 44430 | raw | 0.6097 | 0.423 | 0.841 | 0.539 | 20/16 | 4/2 | 0/0 | 0.419 | 0.566 | [png (thumbnail)](thumbs/948300397.jpg) | [M7 (thumbnail)](thumbs/948300397_vs_M7.jpg) |
| 6 | 1176487902 | 53997 | raw | 0.5932 | 0.303 | 0.895 | 0.540 | 37/30 | 40/1 | 0/0 | 0.542 | 0.676 | [png (thumbnail)](thumbs/1176487902.jpg) | [M7 (thumbnail)](thumbs/1176487902_vs_M7.jpg) |
| 7 | 3237609845 | 53997 | raw | 0.5877 | 0.212 | 0.907 | 0.590 | 31/8 | 66/0 | 0/0 | 0.570 | 0.729 | [png (thumbnail)](thumbs/3237609845.jpg) | [M7 (thumbnail)](thumbs/3237609845_vs_M7.jpg) |
| 8 | 1108059824 | 53997 | raw | 0.5789 | 0.224 | 0.940 | 0.521 | 152/47 | 67/1 | 0/0 | 0.608 | 0.739 | [png (thumbnail)](thumbs/1108059824.jpg) | [M7 (thumbnail)](thumbs/1108059824_vs_M7.jpg) |
| 9 | 3978531923 | 53997 | raw | 0.5443 | 0.250 | 0.807 | 0.534 | 95/43 | 89/2 | 0/0 | 0.437 | 0.695 | [png (thumbnail)](thumbs/3978531923.jpg) | [M7 (thumbnail)](thumbs/3978531923_vs_M7.jpg) |
| 10 | 1240194203 | 53997 | raw | 0.5438 | 0.095 | 0.930 | 0.543 | 249/28 | 69/0 | 0/0 | 0.617 | 0.720 | [png (thumbnail)](thumbs/1240194203.jpg) | [M7 (thumbnail)](thumbs/1240194203_vs_M7.jpg) |
| 11 | 3939111351 (median) | 53997 | raw | 0.5375 | 0.134 | 0.898 | 0.523 | 182/38 | 117/1 | 0/0 | 0.553 | 0.708 | [png (thumbnail)](thumbs/3939111351.jpg) | [M7 (thumbnail)](thumbs/3939111351_vs_M7.jpg) |
| 12 | 850790699 | 53997 | raw | 0.5126 | 0.023 | 0.861 | 0.584 | 439/12 | 84/0 | 0/0 | 0.441 | 0.540 | [png (thumbnail)](thumbs/850790699.jpg) | [M7 (thumbnail)](thumbs/850790699_vs_M7.jpg) |
| 13 | 1341999317 | 53997 | raw | 0.5124 | 0.072 | 0.861 | 0.541 | 249/24 | 136/0 | 0/0 | 0.456 | 0.598 | [png (thumbnail)](thumbs/1341999317.jpg) | [M7 (thumbnail)](thumbs/1341999317_vs_M7.jpg) |
| 14 | 2808420551 | 53997 | raw | 0.5057 | 0.076 | 0.820 | 0.560 | 291/25 | 90/30 | 0/0 | 0.429 | 0.543 | [png (thumbnail)](thumbs/2808420551.jpg) | [M7 (thumbnail)](thumbs/2808420551_vs_M7.jpg) |
| 15 | 3924902780 | 53997 | raw | 0.4985 | 0.057 | 0.855 | 0.521 | 641/47 | 441/2 | 0/0 | 0.532 | 0.708 | [png (thumbnail)](thumbs/3924902780.jpg) | [M7 (thumbnail)](thumbs/3924902780_vs_M7.jpg) |
| 16 | 489804959 | 44430 | raw | 0.4935 | 0.204 | 0.698 | 0.537 | 66/22 | 117/2 | 0/0 | 0.307 | 0.546 | [png (thumbnail)](thumbs/489804959.jpg) | [M7 (thumbnail)](thumbs/489804959_vs_M7.jpg) |
| 17 | 2544642863 | 44430 | raw | 0.4915 | 0.115 | 0.761 | 0.544 | 152/24 | 124/3 | 0/0 | 0.363 | 0.530 | [png (thumbnail)](thumbs/2544642863.jpg) | [M7 (thumbnail)](thumbs/2544642863_vs_M7.jpg) |
| 18 | 2770853879 | 44430 | raw | 0.4431 | 0.091 | 0.624 | 0.564 | 134/22 | 147/20 | 0/0 | 0.295 | 0.489 | [png (thumbnail)](thumbs/2770853879.jpg) | [M7 (thumbnail)](thumbs/2770853879_vs_M7.jpg) |
| 19 | 3931084502 | 44430 | raw | 0.4282 | 0.079 | 0.621 | 0.535 | 202/29 | 298/26 | 0/0 | 0.279 | 0.451 | [png (thumbnail)](thumbs/3931084502.jpg) | [M7 (thumbnail)](thumbs/3931084502_vs_M7.jpg) |
| 20 | 2626593634 | 44430 | raw | 0.4117 | 0.017 | 0.618 | 0.543 | 981/23 | 1015/0 | 0/0 | 0.314 | 0.361 | [png (thumbnail)](thumbs/2626593634.jpg) | [M7 (thumbnail)](thumbs/2626593634_vs_M7.jpg) |
| 21 | 4125736882 | 44430 | raw | 0.3714 | 0.081 | 0.497 | 0.494 | 297/28 | 236/16 | 0/0 | 0.180 | 0.355 | [png (thumbnail)](thumbs/4125736882.jpg) | [M7 (thumbnail)](thumbs/4125736882_vs_M7.jpg) |
| 22 | 572077733 | 44430 | raw | 0.3366 | 0.035 | 0.384 | 0.548 | 392/18 | 616/191 | 0/0 | 0.126 | 0.285 | [png (thumbnail)](thumbs/572077733.jpg) | [M7 (thumbnail)](thumbs/572077733_vs_M7.jpg) |
