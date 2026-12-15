# R22-R H2 | Mature ranking transfer: positive point estimate, STOP at interval gate

H600 fixed historical Train1400 homologues only: ECDet-X Final50, RF-DETR Medium **fixed** Final100 (R12 job 210723, not Best job 212135), and R28 XFinal100 at 2:4:4. W0 is fixed member .70 NMS → WBF .75 → historical order Top100. Reused the serialized H1 HGB and score-only calibrator without refit (SHA256 `1138b6ca833474409d5caeedd767666436280b1978a738bc3fc8174873348e5f`). [Frozen design](PROTOCOL.md), source `f1e8fc78b6a771934919452774dad389ac9c3d28`; [documented pre-CUDA correction](RECOVERY.md), executed source `41c3adde10d6c7af64501ab4afa43a60720e7a9b`. No H600 fitting/selection, no Test1000/H3/M/C/no production, no main or historical verdict changes.

| H600 metric | W0 = monotone (%) | R22-R (%) | Δ pp [paired scene 95% interval] |
|---|---:|---:|---:|
| mAP50–95 | 58.094859 | 58.313155 | **+0.218296 [−0.025937, +0.611580]** |
| AP50 | 84.315072 | 84.564497 | +0.249424 [−0.08714, +0.96876] |
| AP75 | 61.709361 | 61.986649 | +0.277288 [−0.04115, +0.73537] |
| AP90 | 27.757275 | 28.082692 | +0.325417 [−0.02846, +0.65097] |
| AP95 | 9.032990 | 9.175346 | +0.142355 [−1.27201, +0.90685] |

Point mAP threshold, AP50 safeguard, and positive point contrast against the exact same-rank monotone control pass. The 95% lower bound >0 requirement fails. **H2 is inconclusive, not a confirmed gain on mature parents, and not evidence excluding +0.10 pp.** Four of five historical scene folds positive (+.3020 / +.6534 / −.0321 / +.3414 / +.5607 pp); delete-one-scene point range +.1552 to +.3710 pp. All 60,000 boxes/classes/seats are identical, and every class×threshold actual net TP count is unchanged. Net AP differences are ranking effects, not new detections/localization. The positive effects on AP50/75/90/95 remain uncertain.

| Scene subset | Images / scenes | ΔmAP pp [paired scene 95% interval] |
|---|---:|---:|
| A-shared | 229 / 105 | +0.094484 [−0.099566, +0.914299] |
| B-shared | 226 / 127 | +0.254931 [−0.051573, +0.605471] |
| A/B-new | 145 / 132 | +0.575986 [+0.030581, +1.237783] |

Mature detectors had both A and B scenes in training, only B shared with the ranking head. New means relative to all Train1400 scenes, not untouched by project research. This is a descriptive positive slice, not the tested primary gate; 11 classes have GT and new-slice AP95 is −1.4938 pp [−1.8542, +0.9612]. Do not use it to rescue the experiment. H1 +.7008 to H2 +.2183 is descriptive attenuation across different pools, not a causal decomposition.

**Input shifts.** D in 39,071 H2 WBF rows versus 34,099 H1; per-class absolute rank exceeding B training range is 1,508 versus 568 (H2 ball 762, uav 631, bicycle 115). 3.01% of H2 W0 scores are outside the observed B range. RF cluster native score 99th percentile .94727 versus .93604 in H1; D bottom-side decoded std 99th percentile .02235 versus .02583. None establish why the ranking effect weakened. No normalization, fit, ablation or head selection was changed. [Structured complete metrics, gate and diagnostics](evidence/result.json).

## Historical identity and resource receipt

TX `~/projects/mmd/runs/research/r22-r-h2-20261215`. On first attempt, the exporter missed the existing R20 import overlay and failed **before CUDA model initialization**, no images or AP (4 s coarse wall, 2.681 core s). Verified the existing overlay via CPU import with CUDA hidden (5.25 core s, 2.38 s wall), then used it unchanged for the sole FP32 forward pass. Historical W0 candidate bytes were never replaced: the first 12 passed in 7.93 s including startup and stayed in the pass; all 600 images / 179,870 raw rows verified with **zero** coordinate and score drift. Sidecar SHA256 `cf96d1c6742c1e2a70522d7fe8aad1ffd708bf6f3d4cfe54a8b74fb29252b47b`; score bank SHA256 `67fed542aa220ef7ee0524a3f39e70f55be4268a9b07d408d1eadd1efa906bd2`. Assets remain on TX.

Recovered unit `mmd-r22-r-h2-recovered-20261215.service` invocation `7bc7e1851b344eca980cdad617761045`, GPU job wall 157.38 s (plus first 4 s conservatively counted toward budget), 163.908 export-host core s, reported allocation 422.16 MiB and reserved 554 MiB. CPU score phase 29.28065 core s and 29.65 s wall, ~991 MiB process peak RSS; export process peak RSS 2,061,792 KiB. Combined recovered unit 3 GiB cgroup hard peak, triggered cache reclaim (`memory.events:max=525`), no swap or OOM. Both recovered export and score exit 0. [Experiment and recovery receipts](evidence/).

**Stop.** H2 does not justify automatic H3, production integration, or H600 retuning. Existing RealCredit/Agree20/HS were not exercised. The H1 conclusion is unchanged.
