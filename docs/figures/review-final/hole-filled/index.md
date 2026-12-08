# Visual review gallery

22 volumes, sorted by official v15 (best first); 'median' marks the median scored volume (for an even number of scored volumes, the better of the two middle ones). Precision and recall are per volume, on voxels of the scored region, after post-processing. TopoScore counts are predicted/true per dimension (components b0, tunnels b1, cavities b2).

The 13 volumes of scroll 53997 are in-sample for package 1's 192³ member, which was trained on them; only the 9 volumes of scroll 44430 are unseen by package 1. M7, shown in the comparison panels, was trained on all 22.

Legend: #2dc6c6 surface; correct (error map); #ed7342 extra (false positive); #ffcc47 missed (false negative); #83739d unlabelled, not scored; #c1b9ce predicted in unlabelled region

| rank | volume | scroll | labels | v15 | TopoScore | SurfaceDice | VOI | b0 p/t | b1 p/t | b2 p/t | precision | recall | panel | comparison |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 1642047701 | 53997 | hole-filled | 0.8621 | 1.000 | 0.971 | 0.635 | 8/8 | 0/0 | 0/0 | 0.669 | 0.829 | [png (thumbnail)](thumbs/1642047701.jpg) | [M7 (thumbnail)](thumbs/1642047701_vs_M7.jpg) |
| 2 | 3090197578 | 53997 | hole-filled | 0.8302 | 1.000 | 0.943 | 0.572 | 11/11 | 0/0 | 0/0 | 0.594 | 0.746 | [png (thumbnail)](thumbs/3090197578.jpg) | [M7 (thumbnail)](thumbs/3090197578_vs_M7.jpg) |
| 3 | 3545147380 | 44430 | hole-filled | 0.6523 | 0.468 | 0.891 | 0.571 | 20/15 | 7/0 | 0/0 | 0.507 | 0.620 | [png](3545147380.png) | [M7](3545147380_vs_M7.png) |
| 4 | 1176487902 | 53997 | hole-filled | 0.6025 | 0.321 | 0.895 | 0.551 | 37/23 | 40/7 | 0/0 | 0.558 | 0.673 | [png (thumbnail)](thumbs/1176487902.jpg) | [M7 (thumbnail)](thumbs/1176487902_vs_M7.jpg) |
| 5 | 948300397 | 44430 | hole-filled | 0.5985 | 0.388 | 0.840 | 0.538 | 20/14 | 4/3 | 0/0 | 0.423 | 0.564 | [png (thumbnail)](thumbs/948300397.jpg) | [M7 (thumbnail)](thumbs/948300397_vs_M7.jpg) |
| 6 | 3237609845 | 53997 | hole-filled | 0.5877 | 0.212 | 0.907 | 0.591 | 31/8 | 66/0 | 0/0 | 0.577 | 0.727 | [png (thumbnail)](thumbs/3237609845.jpg) | [M7 (thumbnail)](thumbs/3237609845_vs_M7.jpg) |
| 7 | 2813533679 | 53997 | hole-filled | 0.5863 | 0.286 | 0.895 | 0.535 | 38/31 | 3/18 | 0/2 | 0.546 | 0.780 | [png (thumbnail)](thumbs/2813533679.jpg) | [M7 (thumbnail)](thumbs/2813533679_vs_M7.jpg) |
| 8 | 1108059824 | 53997 | hole-filled | 0.5789 | 0.223 | 0.940 | 0.523 | 152/44 | 67/1 | 0/0 | 0.614 | 0.736 | [png (thumbnail)](thumbs/1108059824.jpg) | [M7 (thumbnail)](thumbs/1108059824_vs_M7.jpg) |
| 9 | 3978531923 | 53997 | hole-filled | 0.5456 | 0.246 | 0.806 | 0.542 | 95/37 | 89/8 | 0/0 | 0.446 | 0.692 | [png](3978531923.png) | [M7](3978531923_vs_M7.png) |
| 10 | 3939111351 | 53997 | hole-filled | 0.5433 | 0.135 | 0.898 | 0.538 | 182/33 | 117/11 | 0/0 | 0.563 | 0.706 | [png (thumbnail)](thumbs/3939111351.jpg) | [M7 (thumbnail)](thumbs/3939111351_vs_M7.jpg) |
| 11 | 1240194203 (median) | 53997 | hole-filled | 0.5405 | 0.089 | 0.929 | 0.539 | 249/24 | 69/5 | 0/0 | 0.625 | 0.717 | [png (thumbnail)](thumbs/1240194203.jpg) | [M7 (thumbnail)](thumbs/1240194203_vs_M7.jpg) |
| 12 | 2808420551 | 53997 | hole-filled | 0.5147 | 0.068 | 0.820 | 0.593 | 291/24 | 90/7 | 0/0 | 0.431 | 0.542 | [png (thumbnail)](thumbs/2808420551.jpg) | [M7 (thumbnail)](thumbs/2808420551_vs_M7.jpg) |
| 13 | 1341999317 | 53997 | hole-filled | 0.5125 | 0.073 | 0.860 | 0.541 | 249/21 | 136/0 | 0/0 | 0.462 | 0.596 | [png (thumbnail)](thumbs/1341999317.jpg) | [M7 (thumbnail)](thumbs/1341999317_vs_M7.jpg) |
| 14 | 850790699 | 53997 | hole-filled | 0.5089 | 0.014 | 0.860 | 0.582 | 439/11 | 84/2 | 0/1 | 0.449 | 0.538 | [png (thumbnail)](thumbs/850790699.jpg) | [M7 (thumbnail)](thumbs/850790699_vs_M7.jpg) |
| 15 | 3924902780 | 53997 | hole-filled | 0.5034 | 0.057 | 0.855 | 0.535 | 641/45 | 441/7 | 0/0 | 0.535 | 0.707 | [png (thumbnail)](thumbs/3924902780.jpg) | [M7 (thumbnail)](thumbs/3924902780_vs_M7.jpg) |
| 16 | 2544642863 | 44430 | hole-filled | 0.4890 | 0.111 | 0.761 | 0.541 | 152/22 | 124/1 | 0/0 | 0.364 | 0.529 | [png](2544642863.png) | [M7](2544642863_vs_M7.png) |
| 17 | 489804959 | 44430 | hole-filled | 0.4887 | 0.189 | 0.698 | 0.537 | 66/20 | 117/2 | 0/0 | 0.308 | 0.545 | [png (thumbnail)](thumbs/489804959.jpg) | [M7 (thumbnail)](thumbs/489804959_vs_M7.jpg) |
| 18 | 2770853879 | 44430 | hole-filled | 0.4476 | 0.088 | 0.623 | 0.580 | 134/16 | 147/10 | 0/0 | 0.298 | 0.488 | [png](2770853879.png) | [M7](2770853879_vs_M7.png) |
| 19 | 3931084502 | 44430 | hole-filled | 0.4286 | 0.077 | 0.620 | 0.539 | 202/23 | 298/9 | 0/0 | 0.282 | 0.450 | [png (thumbnail)](thumbs/3931084502.jpg) | [M7 (thumbnail)](thumbs/3931084502_vs_M7.jpg) |
| 20 | 2626593634 | 44430 | hole-filled | 0.4174 | 0.017 | 0.618 | 0.559 | 981/22 | 1015/0 | 0/0 | 0.315 | 0.361 | [png (thumbnail)](thumbs/2626593634.jpg) | [M7 (thumbnail)](thumbs/2626593634_vs_M7.jpg) |
| 21 | 4125736882 | 44430 | hole-filled | 0.3709 | 0.079 | 0.497 | 0.495 | 297/26 | 236/1 | 0/0 | 0.182 | 0.354 | [png (thumbnail)](thumbs/4125736882.jpg) | [M7 (thumbnail)](thumbs/4125736882_vs_M7.jpg) |
| 22 | 572077733 | 44430 | hole-filled | 0.3418 | 0.035 | 0.384 | 0.563 | 392/16 | 616/6 | 0/0 | 0.126 | 0.284 | [png](572077733.png) | [M7](572077733_vs_M7.png) |
