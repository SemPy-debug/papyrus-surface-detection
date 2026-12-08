# Sealed-reserve audit p1all-1205 (SEALED, P1, 7 CTs, 2026-12-05T13:01:34Z)

Package: <home>/vesuvius-work/kaggle/stage-p1all-1205 (handoff label p1all-1205; asset ZIP SHA-256 43c7c986ae69e5f49b0abcb5816a2c37c4615bea3c9471149eea69a11f5defdd;
model checkpoints SHA-256 b7a017dfa582d8493f263b7884493f290ba7f60238b1c089cc21b8bfc94502c3, e08f90c1e9307a3447d1483700624a98ad986289bd7b8baf443865346b4fd727).
Official Kaggle Vesuvius metric v15 on the masks of the staged notebook cell replayed on the laptop GPU; raw labels
and hole-filled labels (3x3x3 closing of the surface, ignore voxels kept, scratch/make_closed_labels.py).
Freeze basis: frozen-packages file <home>/vesuvius-work/scratch/audit7/frozen_packages.tsv (sha256 4090a6c352320ff540a7579dfe97f70144e33e90c96a9d1e535816310117d6e0).

| CT | scroll | shape | v15 raw | Topo raw | SDice raw | VOI raw | v15 hole-filled | Topo hf | SDice hf | VOI hf |
|---|---|---|---|---|---|---|---|---|---|---|
| 535029841 | 44430 | 320x320x320 | 0.4126 | 0.0135 | 0.6012 | 0.5662 | 0.4123 | 0.0131 | 0.6009 | 0.5660 |
| 2517705156 | 44430 | 256x256x256 | 0.5575 | 0.1410 | 0.8749 | 0.5971 | 0.5585 | 0.1448 | 0.8745 | 0.5971 |
| 2669341205 | 44430 | 320x320x320 | 0.5433 | 0.4703 | 0.6171 | 0.5321 | 0.5494 | 0.4914 | 0.6168 | 0.5318 |
| 3049591468 | 44430 | 256x256x256 | 0.4457 | 0.1225 | 0.6291 | 0.5395 | 0.4470 | 0.1078 | 0.6286 | 0.5562 |
| 3060150865 | 44430 | 320x320x320 | 0.4055 | 0.0404 | 0.5745 | 0.5493 | 0.4055 | 0.0406 | 0.5745 | 0.5493 |
| 3866421231 | 44430 | 384x384x384 | 0.4498 | 0.0219 | 0.7137 | 0.5526 | 0.4713 | 0.0175 | 0.7134 | 0.6183 |
| 4107199299 | 44430 | 320x320x320 | 0.4002 | 0.1128 | 0.5120 | 0.5348 | 0.4000 | 0.1015 | 0.5116 | 0.5443 |
| mean |  | n=7 | 0.4592 | 0.1318 | 0.6461 | 0.5531 | 0.4635 | 0.1309 | 0.6458 | 0.5662 |

Wall time 1265 s (score.lock wait 0 s, replay 556 s, hole filling 10 s, scoring 344 + 347 s); inference 533.4 s, 7 of 7 with mirroring, 0 empty fallbacks.
