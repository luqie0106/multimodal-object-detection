# H600 prediction complementarity: C3 and Final60 parents

This analysis reads the fixed H600 exports from C3 Final100, RGB-only Final60 and RPSB Final60. All banks use the same NMS 0.70, competition confidence cutoff and official per-image Top100 before coverage/AP. It does not run model inference. Source hashes and full per-class tables are in `report.json`.

## AP after the production single-model contract

| Model | mAP50–95 | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|
| C3 | 54.1487 | 80.3726 | 55.7718 | 26.1455 | 8.1382 |
| RGB-only Final60 | 55.9721 | 82.0946 | 58.5851 | 26.8738 | 10.6104 |
| RPSB Final60 | 55.9385 | 81.8405 | 58.4194 | 27.1228 | 11.2975 |

## GT coverage after Top100

Coverage is each GT's maximum IoU with a same-class retained box. Rows do not represent one-to-one recall. `RPSB only` and `RGB only` are unique GT hits against one another at the indicated threshold.

At IoU 0.50: C3 3808/4028; RGB-only 3822/4028; RPSB 3826/4028; shared new-parent hits 3785; RGB-only unique 37; RPSB unique 41; shared misses 165.
At IoU 0.75: C3 2767/4028; RGB-only 2770/4028; RPSB 2804/4028; shared new-parent hits 2671; RGB-only unique 99; RPSB unique 133; shared misses 1125.
At IoU 0.90: C3 1071/4028; RGB-only 1142/4028; RPSB 1133/4028; shared new-parent hits 1032; RGB-only unique 110; RPSB unique 101; shared misses 2785.
At IoU 0.95: C3 386/4028; RGB-only 428/4028; RPSB 419/4028; shared new-parent hits 352; RGB-only unique 76; RPSB unique 67; shared misses 3533.

### Per-class unique hits at IoU 0.75

| Class | GT | C3 covered | RGB covered | RPSB covered | RGB-only unique vs RPSB | RPSB-only unique vs RGB | Both new | Both miss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| person | 1542 | 986 | 999 | 1005 | 44 | 50 | 955 | 493 |
| boat | 40 | 30 | 32 | 33 | 0 | 1 | 32 | 7 |
| animal | 833 | 602 | 587 | 593 | 17 | 23 | 570 | 223 |
| seat | 161 | 141 | 143 | 145 | 1 | 3 | 142 | 15 |
| sign | 218 | 144 | 136 | 140 | 2 | 6 | 134 | 76 |
| bicycle | 203 | 119 | 121 | 123 | 9 | 11 | 112 | 71 |
| car | 439 | 306 | 305 | 317 | 6 | 18 | 299 | 116 |
| ball | 25 | 8 | 12 | 10 | 3 | 1 | 9 | 12 |
| light | 412 | 327 | 328 | 326 | 14 | 12 | 314 | 72 |
| garbage can | 74 | 48 | 48 | 52 | 2 | 6 | 46 | 20 |
| uav | 71 | 47 | 50 | 51 | 1 | 2 | 49 | 19 |
| tricycle | 10 | 9 | 9 | 9 | 0 | 0 | 9 | 1 |

## Localization and shared residuals

For each GT, each model contributes its highest-IoU same-class prediction. Statistics below include only GTs for which both models have IoU ≥0.50; a prediction may be selected for more than one GT, so these are GT-wise localization diagnostics rather than one-to-one object matches. Center residuals are normalized by GT width/height and size residuals are log(predicted/GT).

- `C3__vs__RGB-only Final60`: 3753 jointly matched GT; selected-box IoU median 0.952; best-IoU correlation 0.9100827694711657; confidence correlation 0.8626835631156745.
  - dx_gtw: signed-error correlation 0.7941430187497693, mean absolute residual gap 0.01926673633846942.
  - dy_gth: signed-error correlation 0.8192913293395897, mean absolute residual gap 0.012516843036050308.
  - log_width_ratio: signed-error correlation 0.8662014732020477, mean absolute residual gap 0.037459258851340674.
  - log_height_ratio: signed-error correlation 0.835129589963944, mean absolute residual gap 0.02749353111500695.
- `C3__vs__RPSB Final60`: 3756 jointly matched GT; selected-box IoU median 0.952; best-IoU correlation 0.9132104772561834; confidence correlation 0.8479759651621969.
  - dx_gtw: signed-error correlation 0.81158258731406, mean absolute residual gap 0.01866165944516875.
  - dy_gth: signed-error correlation 0.8274657485322942, mean absolute residual gap 0.012609394903254663.
  - log_width_ratio: signed-error correlation 0.8696126540693079, mean absolute residual gap 0.037318985929173557.
  - log_height_ratio: signed-error correlation 0.8412585421838786, mean absolute residual gap 0.02699397410177151.
- `RGB-only Final60__vs__RPSB Final60`: 3785 jointly matched GT; selected-box IoU median 0.971; best-IoU correlation 0.9444623707348565; confidence correlation 0.8964581807568432.
  - dx_gtw: signed-error correlation 0.837599186728289, mean absolute residual gap 0.01406730751113384.
  - dy_gth: signed-error correlation 0.8737587316566463, mean absolute residual gap 0.008905682313035398.
  - log_width_ratio: signed-error correlation 0.9188161846949703, mean absolute residual gap 0.02588811377185263.
  - log_height_ratio: signed-error correlation 0.8886659906259949, mean absolute residual gap 0.019518050214597557.

On 3785 GTs jointly covered by both new parents at IoU≥0.50, their IoU improvements over C3 correlate at 0.8121816952988556. The JSON provides each parent’s gain distribution and all IoU-threshold class counts.

## Interpretation boundary

This report describes H600 prediction overlap and localization. It does not establish a production-fusion gain or statistical generalization; fused-pool AP and scene bootstrap belong to the separate strong-pool report. Shared GT-wise residuals are evidence about prediction dependence, not proof that the models learned identical internal features.
