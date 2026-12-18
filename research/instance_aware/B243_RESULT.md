# B243 Instance-aware Fusion: STOP visual identity transfer

**Fail the frozen equal-dose visual gate.** Opening WBF bridges increased the overall development AP point estimate, but the test does not support a unique contribution from visual instance identity. Do not export mature features, restart fitting or transfer to production under this protocol.

## Official E05 scoring

243 B images in 163 separate scene groups; 5 held-out folds, 499 paired scene resamples. Numbers are percentages, differences in percentage points (pp). Every arm reproduced the official E05 readout with its accelerated AP bootstrap ledger, including a cloned-scene/tied-confidence resample. No H600 or Test1000 was read.

| Arm | mAP50–95 | AP50 | AP75 | AP90 | AP95 | Bridges / vetoes |
|---|---:|---:|---:|---:|---:|---:|
| REF | 44.96378 | 66.8810 | 45.8953 | 21.8703 | 4.1432 | 0 / 0 |
| GEO | 44.96378 | 66.8810 | 45.8953 | 21.8703 | 4.1432 | 0 / 0 |
| NATIVE | 45.52913 | 68.3407 | 45.7867 | 21.7674 | 4.1360 | 4,634 / 8 |
| PERM | 45.51423 | 68.1873 | 45.6264 | 21.8507 | 4.1350 | 4,024 / 15 |
| MATCH_NATIVE | 45.41628 | 67.7074 | 46.0272 | 21.8412 | 4.1395 | 1,509 / 1 |
| MATCH_GEO | 45.47536 | 67.7587 | 46.1454 | 21.8356 | 4.1388 | 1,509 / 1 |

| Paired endpoint | Δ mAP (pp) | 95% scene-paired CI (pp) | Positive folds |
|---|---:|---:|---:|
| NATIVE − REF | +0.56535 | [+0.01124, +2.24743] | 4/5 |
| NATIVE − GEO | +0.56535 | [+0.01124, +2.24743] | 4/5 |
| NATIVE − PERM | +0.01489 | [−0.10715, +0.11887] | 3/5 |
| MATCH_NATIVE − MATCH_GEO | −0.05909 | [−0.12792, −0.00862] | 2/5 |

## Actual causal contrast and limits

- **An unmatched comparison was encouraging, but depended on action availability.** The natural geometry head never crossed the action thresholds. NATIVE's +0.56535 pp is therefore not a test of visual features alone. The shuffle actually moved 189,434/192,454 (98.43%) encoded rows within the prescribed strata, kept geometry/score/class intact and retained nearly the same AP. Action counts differ, so the shuffle comparison alone is not a fully equal-dose feature test.
- **The equal-dose visual comparator was negative.** Exactly 1,510 actions on each side, same opportunity blocks, with 420 alternative actions actually chosen (27.8%). The fixed-dose result favors geometry slightly; no threshold was re-chosen. This tests object choice within matched opportunity blocks, not all possible visual positioning or optimal association.
- **Overall positive AP is ball-dependent.** Ball contributes +0.57926 pp to NATIVE vs REF at the 12-class denominator; the other 11 classes together contribute −0.01391 pp. NATIVE's matched GT gains/losses at IoU .50/.75/.90/.95 are 1/2, 7/13, 6/8 and 0/0. Weak lower-IoU score/competition improvement should not be called new strict native localization. Scoring and set effects were not separated by a score-only counterfactual.
- **Cross-object identity still not proven.** There are 121 labelled different-instance pairs representing 50 distinct per-image GT pair events in 35 scenes. In every held-out fold the native pair AUC was below geometry (native .631–.816 vs geometry .770–.866). Only 172/4,634 NATIVE bridge actions are affirmatively supported by unambiguous jointly labelled links; the rest have insufficient labels and are not counted as errors. Two of eight vetoes contradict an available same-GT positive and six are unlabelled; there is no validated crowded-object veto. This does not rule out better explicit visual identity evidence under different supervision, nor generalize to unobserved post-NMS candidates or mature models.

## Receipt

The bounded service exited 0: 87.11 core seconds, 87.68 s wall, peak RSS 1.2974 GiB, zero GPU. It ran independently on physical core 7, under the existing resource guard, without taking the shared heavy-replay lock or editing FIFO. [Full metrics and counts](B243_SUMMARY.json), [resource and private replay asset identity](B243_RESOURCE.txt), [frozen protocol](B243_PROTOCOL.md). No change to main, incumbent production, or other experiments.
