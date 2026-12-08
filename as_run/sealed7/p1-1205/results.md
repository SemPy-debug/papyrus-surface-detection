# Sealed-reserve audit p1-1205 (SEALED, P2, 7 CTs, 2026-12-05T13:22:37Z)

Package: <home>/vesuvius-work/kaggle/stage-p1-1205 (handoff label p1-1205; asset ZIP SHA-256 3cc591a864359d73d88e2b1a4fc95ccc6804ff72ab5d37b65f04ff65d6529734;
model checkpoints SHA-256 239fef61cb828ebb2dc32f67d83a8695aa68d573632ddbd0a3f021e23dd254db, e08f90c1e9307a3447d1483700624a98ad986289bd7b8baf443865346b4fd727).
Official Kaggle Vesuvius metric v15 on the masks of the staged notebook cell replayed on the laptop GPU; raw labels
and hole-filled labels (3x3x3 closing of the surface, ignore voxels kept, scratch/make_closed_labels.py).
Freeze basis: frozen-packages file <home>/vesuvius-work/scratch/audit7/frozen_packages.tsv (sha256 4090a6c352320ff540a7579dfe97f70144e33e90c96a9d1e535816310117d6e0).

| CT | scroll | shape | v15 raw | Topo raw | SDice raw | VOI raw | v15 hole-filled | Topo hf | SDice hf | VOI hf |
|---|---|---|---|---|---|---|---|---|---|---|
| 535029841 | 44430 | 320x320x320 | 0.4163 | 0.0136 | 0.6134 | 0.5644 | 0.4160 | 0.0130 | 0.6131 | 0.5643 |
| 2517705156 | 44430 | 256x256x256 | 0.5624 | 0.1570 | 0.8742 | 0.5982 | 0.5638 | 0.1618 | 0.8738 | 0.5983 |
| 2669341205 | 44430 | 320x320x320 | 0.5430 | 0.4703 | 0.6159 | 0.5324 | 0.5503 | 0.4954 | 0.6155 | 0.5321 |
| 3049591468 | 44430 | 256x256x256 | 0.4498 | 0.1107 | 0.6416 | 0.5487 | 0.4553 | 0.0949 | 0.6412 | 0.5783 |
| 3060150865 | 44430 | 320x320x320 | 0.4057 | 0.0428 | 0.5734 | 0.5490 | 0.4052 | 0.0411 | 0.5734 | 0.5490 |
| 3866421231 | 44430 | 384x384x384 | 0.4504 | 0.0175 | 0.7223 | 0.5496 | 0.4596 | 0.0152 | 0.7219 | 0.5783 |
| 4107199299 | 44430 | 320x320x320 | 0.4022 | 0.1225 | 0.5089 | 0.5353 | 0.4019 | 0.1117 | 0.5086 | 0.5439 |
| mean |  | n=7 | 0.4614 | 0.1335 | 0.6499 | 0.5540 | 0.4646 | 0.1333 | 0.6497 | 0.5634 |

Wall time 1224 s (score.lock wait 0 s, replay 508 s, hole filling 7 s, scoring 352 + 351 s); inference 484.8 s, 7 of 7 with mirroring, 0 empty fallbacks.
