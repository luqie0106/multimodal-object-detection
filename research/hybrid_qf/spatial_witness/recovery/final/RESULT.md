# B700 independent spatial witness: result

700 B700 images / 290 scenes, five immutable scene folds, D/E/R/GD actual candidate geometry and one frozen stride-8 RGB feature map per image. W0 reproduced exactly. All three learned arms have the same candidate sets, frozen action opportunity and doses, model capacity, optimization, score ranks, and evaluation. GEOM zeroes vision; PERM breaks candidate binding within the declared strata; REAL matches original pixels. Percentages below are actual overall twelve-class mAP50–95 or AP at the stated IoU, not Oracle counts.

| arm | mAP50–95 | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|
| REF | 43.301306 | 68.652356 | 43.213116 | 13.956698 | 5.730686 |
| GEOM | 43.295485 | 68.666336 | 43.196371 | 13.875683 | 5.769150 |
| REAL | 43.249270 | 68.666336 | 43.196416 | 13.873713 | 5.385208 |
| PERM | 43.259922 | 68.666340 | 43.288922 | 13.880243 | 5.392390 |

| REAL comparison | ΔmAP pp | paired scene 95% interval pp | positive folds |
|---|---:|---:|---:|
| REF | -0.052036 | [-0.190148, -0.006856] | 2/5 |
| GEOM | -0.046215 | [-0.196887, -0.003623] | 3/5 |
| PERM | -0.010652 | [-0.059121, -0.000130] | 1/5 |

| arm | replacement/reserve actions | replacement same GT higher/lower IoU | reserve no-TP@.50 | no-other-source rescued @.50 / .90 / .95 (both tracks) | crowded old TP lost (both tracks) | predicted duplicate alerts on known different crowded GT pairs @.50 |
|---|---:|---:|---:|---:|---:|---:|
| GEOM | 700/700 | 142/139 | 695 | 0 / 0 / 6 | 0 | 598/884 |
| REAL | 700/700 | 136/141 | 695 | 0 / 1 / 0 | 0 | 585/884 |
| PERM | 700/700 | 123/137 | 695 | 0 / 1 / 0 | 0 | 586/884 |

Frozen outcome: **STOP**. Crowded distinct-GT alerts diagnose the learned edge score; they are not equivalent to causal suppression. Actual crowded original TP losses are shown separately. An underperforming witness is evidence about this feature slice, action menu and frozen head, not proof no alternative spatial feature can help. No Test1000, H600 fit, or production.

FP16 equality-to-.50 ambiguous crowded pairs: {'GEOM': 1, 'REAL': 0, 'PERM': 0}. Since the OOF actions are exactly preserved, this only affects the secondary crowd alert audit, not AP.

Aggregate accounting (failed launch + real prepare + GPU extraction + failed CPU import + one real 15-fold fit + successful replay of sealed actions): GPU lock **103.064 s**, CPU **162.404 core-s**, accumulated active wall **273.623 s**, disk **107.68 MiB**; CPU score RAM peak 1.883 GiB, swap peak 0 B, service exit 0. Originally sealed extraction is reused with no new GPU use. Score SHA256: `c84aac21e01e8f1ddd6e95d102509e793dfa0e28fbdd79350453ecfcf7098272`.
