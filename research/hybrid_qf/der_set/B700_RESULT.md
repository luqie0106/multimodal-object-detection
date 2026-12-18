# Native-compete V1: B700 frozen result

**Scientific STOP. Engineering COMPLETE, exit 0.** The pre-registered REAL guarded endpoint did not beat either the exact WBF reference or the equal-dose geometry control. No H600 evaluation, Test1000, production packaging, additional tuning, refit, or rescore was performed for this report.

- Preregistered [execution and decision rules](https://github.com/luqie0106/multimodal-object-detection/blob/33621f0c817b8cbc678fe3bcab7a15eb202f5b73/research/hybrid_qf/der_set/B700_EXECUTION.md), implementation `33621f0c817b8cbc678fe3bcab7a15eb202f5b73`.
- [B700 input identity, exact baseline and FIFO #127 admission](B700_ADMISSION.md). All three trial arms share the same independent D/R/E native candidate menu. D uses its own verified same-forward candidates and queries, not rank-aligned historical detections; REF is the original, untouched historical WBF output. E uses one query interface across all 700 frames.
- 700 B700 frames in 290 scenes, 5,296 GT. Five scene-exclusive holdouts (139 / 137 / 136 / 136 / 152 frames); 15 independently fitted models, 4,206 effective updates, 16,800 training image-passes. All first checked REAL gradient groups were finite and nonzero. The 40 admitted batches were included in the scheduled updates and paid budget. No early snapshot selection.

## Competition scorer (%)

| Endpoint | mAP50–95 | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|
| Historical REF | 44.153933 | 70.103969 | 45.166643 | 14.547617 | 5.624455 |
| REAL active | 23.205674 | 39.038591 | 23.067109 | 6.450892 | 1.292887 |
| GEOM active | 19.754969 | 33.080146 | 19.710927 | 5.221029 | 1.285235 |
| PERM active | 23.388154 | 39.269655 | 23.185430 | 6.882649 | 1.530308 |
| **REAL guarded** | **43.959221** | **69.704690** | **45.012015** | **14.537264** | **5.624171** |
| GEOM guarded | 44.002631 | 69.795834 | 45.050062 | 14.539696 | 5.624323 |
| PERM guarded | 43.891701 | 69.579887 | 44.959444 | 14.533550 | 5.624129 |

REAL guarded minus REF / GEOM guarded / PERM guarded: **−0.194712 / −0.043410 / +0.067520 pp**. The frozen gate requires all three differences to be positive. REAL guarded lost to REF on each of the five scene folds (−0.221812 / −0.117075 / −0.288511 / −0.144944 / −0.124022 pp), and exceeded GEOM guarded on one of five. Fold scores are diagnostic, not pooled uncertainty intervals. No additional statistical gate was introduced.

## What actually changed

| Arm | Guarded native adds | Guarded generated adds | REF seats displaced | Frames unchanged | Active AP75 rescue / damage | Active AP90 rescue / damage | Active AP95 rescue / damage |
|---|---:|---:|---:|---:|---:|---:|---:|
| REAL | 200 | 184 | 384 | 568 | 133 / 682 | 123 / 303 | 75 / 158 |
| GEOM | 242 | 101 | 343 | 557 | 118 / 752 | 121 / 355 | 80 / 176 |
| PERM | 249 | 209 | 458 | 519 | 132 / 665 | 126 / 293 | 85 / 169 |

REAL guarded rescued/damaged **4/3**, **1/1**, **0/1** GT matches at .75/.90/.95, respectively. Exact baseline preservation of the guaranteed prefix was asserted on all images; additions compete only in the remaining seats. For REAL the active de-duplication ledger counted 9,998 same-seed, 4,341 geometry and 63 learned-link rejects; the later guarded ledger records 9,327 guard vetoes. These are different checks with different denominators, not a decomposition of AP or unique GT.

The unguarded active set is a diagnostic replacement, not a competitive substitute for REF: real features recover some strictly localized GT that REF misses, but lose more existing matches at each strict threshold. More importantly, true image-linked features do not yield a robust increase over both equal-dose controls. Retaining the historical top 92 contains harm, but the tail mostly changes results without adding useful matches. This run does not isolate the causal effect of ranking, geometry generation or the prefix protection: active/guarded change several downstream decisions. It does not show that genuine native features contain no detection information; the result applies to this interface, head, loss, candidate budget, dose and decoder. Pre-existing historical STOP decisions are unchanged, and new V2 assets are not V2 performance evidence.

## Resource receipt and assets

| Measurement | Formal service | Cumulative including CPU admission/control | Hard limit |
|---|---:|---:|---:|
| GPU lock (seconds) | 81.980 | 81.980 | 1,080 |
| CPU (core-seconds) | 111.519 | 133.683 | 1,800 |
| Wall (seconds, execution not queue time) | 113.187 | 137.312 | 1,680 |
| RSS accounting (cgroup peak) | 2,844,286,976 B (2.65 GiB) | peak, not sum | 6 GiB |
| CUDA allocator peak reserved | 111,149,056 B (106 MiB) | peak, not sum | 4 GiB |
| Swap | 0 | 0 | 0 |

The 40-batch resource receipt forecast 181.35 s remaining against 1,071.82 s remaining. Actual GPU fitter stage (inside the lock) was 80.010 s. Scoring took 9.204 s wall. Formal service hashed output total is **290,732,969 bytes** (see exact listed files in machine receipt; does not include pre-existing assets, small glue or operating logs). The preceding D/R export and recovery are separately accounted in the admission report.

The published [aggregate scorer report](evidence/b700_v1/report.json) contains pooled and per-class AP, each threshold, all fold endpoints, scored-match rescue/damage totals, and adoption/de-duplication. The [formal service receipt](evidence/b700_v1/complete.json), [training receipt](evidence/b700_v1/trained.json), [admission receipt](evidence/b700_v1/gpu-admission.json), and [byte hashes](evidence/b700_v1/SHA256SUMS) are exact copies from the run. The receipt indexes the 15 model endpoints, three OOF output files, fit cache and frozen reference by SHA256. Those row-level assets remain on TX in `runs/research/der-native-compete-b700-20261218a/result/`; none are included in this commit.
