# GD-T12 original-box competition: B700 fixed replay

**Do not export or deploy either of the two frozen policies.** One recovers source-exclusive strict matches but loses overall AP; the other has a small positive B700 point and interval but fails its five-fold consistency standard. No inference/fit reruns or mature-bank scoring.

| Arm | mAP50–95 | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|
| W0 REF | 43.301306 | 68.652356 | 43.213116 | 13.956698 | 5.730686 |
| G-GD matched seat | 43.213925 | 68.641222 | 42.919258 | 14.130493 | 5.919996 |
| G-3 equal-action control | 43.305450 | 68.653289 | 43.250239 | 14.315052 | 5.500328 |
| R-GD reserve | 43.310609 | 68.686033 | 43.220474 | 13.956685 | 5.730686 |
| R-3 equal-action control | 43.301499 | 68.653587 | 43.212965 | 13.956694 | 5.730686 |

| Contrast | mAP delta, pp | 95% scene-paired interval, pp | Positive folds |
|---|---:|---:|---:|
| G-GD vs REF | −0.087380 | [−1.645494, +0.093736] | 1/5 |
| G-3 vs REF | +0.004144 | [−0.424553, +0.118925] | 2/5 |
| G-GD vs G-3 | −0.091525 | [−0.998370, +0.148155] | 1/5 |
| R-GD vs REF | +0.009303 | [+0.000484, +0.018969] | 3/5 |
| R-3 vs REF | +0.000194 | [−0.002933, +0.004256] | 2/5 |
| R-GD vs R-3 | +0.009109 | [+0.000278, +0.018798] | 2/5 |

- **Geometry:** 699 common images, 10,140 jointly eligible slots, one equal seat changed per common image. The sole other image had only the three-family donor and was unchanged in both arms. Formal gains/losses at .50/.75/.90/.95: G-GD **1/2, 14/40, 54/45, 60/36**; G-3 **2/2, 9/13, 30/36, 31/33**. Of GD's additions at .90/.95, **19/26** are not matched at that threshold by any same-class original F/R/D candidate. The AP95 lift relative to G-3 is +0.420 pp, but GD's AP75 falls −0.294 pp vs REF and −0.331 pp vs G-3. Real localization evidence, not a net mAP improvement.
- **Reserve:** 700 changes per arm, same original last-seat score and ordinal, no extra seat. Donor category may vary; histograms are retained. Gains/losses at .50/.75/.90/.95: R-GD **12/2, 7/1, 2/0, 0/0**; R-3 **3/2, 0/1, 0/0, 0/0**. At .50 the 700 GD donors contain 12 TPs, 6 unmatched same-class-overlap duplicates, 22 wrong-class overlaps, and 660 without a qualifying overlap (background and inadequate localization combined). The two new .90 TPs are both raw-source-exclusive. This tests blind rank-first rescue with a bottom-slot score, not all possible rescue mechanisms.
- Exact W0 historical mAP and all 600 historical bootstrap draws over all ten official AP thresholds reproduced, with original 700×100 seats and 290 scenes. See [paired results and aggregate matching](Aggregate.json) for per-class results and all folds. H600's 1280 manifest and B2's H371 subset have **zero** shared image IDs with the B700 GD bank. Manifest identities only were read; no prediction or label banks were opened for that check. Three-way effects cannot be inferred or added.
- Retain GD as a candidate provider only where the decision layer has independent evidence about *when* to change a box. Do not repeat blind average, score-only credit, always replace or bottom-slot reserve. No mature export, production or model fitting authorized by this result; main and current production untouched.

## Receipt

Frozen code: `b79970359b038f6a0b004e28f395dffb8539f3ff`. TX service `mmd-gdt12-proposal-b700-20261218a.service`, invocation `08d996bfe9c747ca8084e05b0f398385`. Beijing 11:16:11 to 11:16:30. Exit **0**, shared lock released. Journald: **18.601 core-s, 19.237 wall-s, 617.6 MiB RAM peak**, single physical core, no swap/GPU. Tiny preflight and synthetic demo outside the service remain within original allocation.

| TX asset under `runs/research/gdt12-native-competition-20261218a` | SHA256 |
|---|---|
| `out/sealed-actions.json` | `33b91043439c415713712d92c5862bfc11a7b08af02a67d584831dd84c5e5738` |
| `out/seal.json` | `7a5db2fc52b57f0fd83d95ec54cc1aa2401a8597551aaa415fb5133cd86490b7` |
| `out/evaluation-ledger.npz` | `4e73cdbd869cb565485aeb9219289d920b57c2141c785595aa2172e4d7e5fc40` |
| `out/result.json` (aggregate copied and verified) | `18e07ac7de35f9097a312be6dad501ba86118b0507116629392fa3d5a9baa594` |
| `service.log` | `f7336ce8e7aa19bda88ba77fe0c5366c7e14f34fe699da7cf4d1cb3933afde41` |

Only code, aggregate and this receipt are published to the private repository; original/query IDs, row coordinates and GT matching arrays stay on TX.
