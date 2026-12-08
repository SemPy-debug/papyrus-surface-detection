# Sealed-reserve audit m7only-1204b (SEALED, REF, 7 CTs, 2026-12-05T13:43:01Z)

Package: <home>/vesuvius-work/kaggle/stage-m7only-1204b (handoff label m7only-1204b; asset ZIP SHA-256 1b3792c59bcbefb272adb578f9b5087f8232dab7ea954c383e9ac785e2f89ae3;
model checkpoints SHA-256 17465b77591b794638e671f1a9f79c4cf1e79821f302e6fc235e3725e5da7d7e).
Official Kaggle Vesuvius metric v15 on the masks of the staged notebook cell replayed on the laptop GPU; raw labels
and hole-filled labels (3x3x3 closing of the surface, ignore voxels kept, scratch/make_closed_labels.py).
Freeze basis: frozen-packages file <home>/vesuvius-work/scratch/audit7/frozen_packages.tsv (sha256 4090a6c352320ff540a7579dfe97f70144e33e90c96a9d1e535816310117d6e0).

Note: contains the public M7 checkpoint, trained on all 786 public CTs including these 7: in-sample for M7 (optimistic)

In-sample: yes. The package contains the public M7 checkpoint (trained on all 786 public CTs, these included):
its score is optimistic and never fills RESERVE_V15_RAW / RESERVE_V15_CLOSED.

| CT | scroll | shape | v15 raw | Topo raw | SDice raw | VOI raw | v15 hole-filled | Topo hf | SDice hf | VOI hf |
|---|---|---|---|---|---|---|---|---|---|---|
| 535029841 | 44430 | 320x320x320 | 0.5470 | 0.0904 | 0.9033 | 0.5822 | 0.5462 | 0.0876 | 0.9031 | 0.5824 |
| 2517705156 | 44430 | 256x256x256 | 0.7338 | 0.4737 | 0.9777 | 0.7128 | 0.7419 | 0.5000 | 0.9776 | 0.7134 |
| 2669341205 | 44430 | 320x320x320 | 0.6603 | 0.4826 | 0.9185 | 0.5544 | 0.6813 | 0.5525 | 0.9184 | 0.5546 |
| 3049591468 | 44430 | 256x256x256 | 0.6934 | 0.4937 | 0.9440 | 0.6139 | 0.6584 | 0.4478 | 0.9441 | 0.5532 |
| 3060150865 | 44430 | 320x320x320 | 0.6248 | 0.3017 | 0.9163 | 0.6102 | 0.6265 | 0.3076 | 0.9162 | 0.6102 |
| 3866421231 | 44430 | 384x384x384 | 0.6973 | 0.5145 | 0.9463 | 0.6049 | 0.6474 | 0.4135 | 0.9464 | 0.5488 |
| 4107199299 | 44430 | 320x320x320 | 0.5824 | 0.2967 | 0.8707 | 0.5389 | 0.5761 | 0.2738 | 0.8703 | 0.5409 |
| mean |  | n=7 | 0.6484 | 0.3790 | 0.9252 | 0.6025 | 0.6397 | 0.3690 | 0.9252 | 0.5862 |

Wall time 858 s (score.lock wait 0 s, replay 156 s, hole filling 6 s, scoring 351 + 340 s); inference 142.6 s, 0 of 7 with mirroring, 0 empty fallbacks.
