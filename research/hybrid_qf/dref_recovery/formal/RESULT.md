# V2 formal result: closed, no production recommendation

Both frozen A4→B8 and B4→B8 completed exactly **2,100 effective updates each** and locked H600 inference. The complete preregistered CPU scorer later exited 0. No new detection, GPU time, fit, model selection, candidate changes or Test1000 access were involved in the scoring recovery. H predictions remained byte-identical. This is mature crossed-endpoint **S0**, not RealHS or a leaderboard result.

## H600 whole-set score (%)

| Pool | Arm | mAP50–95 | AP50 | AP75 | AP90 | AP95 |
|---|---|---:|---:|---:|---:|---:|
| P2E2 | Historical exact REF | 60.37647 | 85.17479 | 65.50160 | 28.81901 | 9.83327 |
| P2E2 | Same-endpoint REF* | 60.39064 | 85.20402 | 65.49199 | 28.82761 | 9.92114 |
| P2E2 | A4→B8 | 33.23545 | 45.80701 | 35.57306 | 18.59519 | 8.05038 |
| P2E2 | B4→B8 | 32.97130 | 45.76164 | 35.12779 | 18.59592 | 8.69796 |
| P2E2 | A4→B8, inference visual permutation | 34.68379 | 49.27429 | 36.48401 | 19.01737 | 6.76554 |
| P13E2 | Historical exact REF | 60.46408 | 85.17716 | 66.15723 | 28.54931 | 9.87161 |
| P13E2 | Same-endpoint REF* | 60.45292 | 85.18545 | 66.08792 | 28.54601 | 9.85702 |
| P13E2 | A4→B8 | 33.35039 | 45.71139 | 35.61186 | 18.95315 | 8.09107 |
| P13E2 | B4→B8 | 32.85316 | 45.14377 | 35.09610 | 18.66353 | 8.71209 |
| P13E2 | A4→B8, inference visual permutation | 35.13689 | 49.60387 | 37.04192 | 19.37056 | 7.03742 |

Historical→REF* changes only +0.01417 / −0.01116 pp. Relative to same-endpoint REF*, A4→B8 is −27.15519 / −27.10253 pp and B-only −27.41934 / −27.59976 pp. A-start vs equal-dose B-only gives +0.26415 / +0.49723 pp, but does not make the design competitive. The independent H145 scene slice fails as well (P2 REF* 53.20161 → 31.44825 / 28.60848; P13 53.48633 → 31.82357 / 29.36118).

## High-precision fixed-output match comparison

Entries are **retained / rescued / damaged GT identities** using the actual final one-to-one same-class scoring order. Counts use set membership per threshold, not identical proposal IDs. The complete [paired counts](paired-hit-summary.json) include the historical anchor, same-endpoint anchor and locked permutation.

| Pool | Anchor | Arm | IoU .75 | IoU .90 | IoU .95 |
|---|---|---|---|---|---|
| P2E2 | historical | A4→B8 | 2892 / 93 / 327 | 1119 / 207 / 211 | 384 / 152 / 93 |
| P2E2 | historical | B4→B8 | 2920 / 106 / 299 | 1119 / 228 / 211 | 383 / 159 / 94 |
| P2E2 | same-endpoint | A4→B8 | 2890 / 95 / 326 | 1121 / 205 / 210 | 386 / 150 / 91 |
| P2E2 | same-endpoint | B4→B8 | 2919 / 107 / 297 | 1120 / 227 / 211 | 384 / 158 / 93 |
| P13E2 | historical | A4→B8 | 2894 / 98 / 318 | 1126 / 209 / 212 | 384 / 155 / 88 |
| P13E2 | historical | B4→B8 | 2923 / 115 / 289 | 1125 / 238 / 213 | 382 / 162 / 90 |
| P13E2 | same-endpoint | A4→B8 | 2891 / 101 / 317 | 1126 / 209 / 210 | 383 / 156 / 88 |
| P13E2 | same-endpoint | B4→B8 | 2920 / 118 / 288 | 1125 / 238 / 211 | 381 / 163 / 90 |

At IoU .95, the two fitted models have more matched GTs in both pools but lower AP95 in both. The net matched count ignores precision, score order and class macro weighting, and is not proof of improvement. At .75, losses exceed rescues substantially. Only 9,794 / 9,917 REF* seats survived in the A4→B8 outputs; the 25,551 / 25,530 new boxes document genuine action, not useful decisions. These counts do not identify the contribution of any one failure mechanism. Visual permutation improved overall mAP relative to A4→B8 by +1.44834 / +1.78650 pp and lowered AP95; it neither reaches the reference nor establishes an equal-training-dose causal effect.

**Decision:** terminate current V2 active configuration; keep the historical production reference and all genuine weights/candidates; no production validation or follow-on is proposed from this locked run. This rejects the tested mechanism/configuration in the mature pair, not all learned set prediction.

## Portable trace

1. The failed scoring attempts respectively exposed an H annotation SHA literal missing `391` and a one-line pool lookup typo: iterating the current pool's `members` but indexing the outer `pred` dictionary by arm. Same H data, no relaxed check: independently rehash the original file against the original mature export's exact pin. Correct access to the already-validated schema is `members[arm][stem]`. The initial user-systemd CPU-only launch also rejected ineffective affinity before opening data; the preserved replacement used explicit `taskset -c 6`.
2. Original stage T plan `d4be673beb9676b5b5cfcebbdc12e5f673792370b15d3c6de34bc85c99c6ea3b`. Both input terminal model SHAs, all input prediction SHAs, original reference replay and actual scorer SHA are recorded in [score admission](score-admission.json). On TX, the true checkpoints and frozen predictions stay in `runs/research/v2-train1400-stage-t-dref-reader-20261219a/result/`; no checkpoints, predictions or labels are uploaded.
3. [Formal score JSON](H_results.json) SHA256 `51715238d4e0fc176f8c15434d1e0e97da9b9b51dd02a2584ee560d22b535dff`. [Final resource receipt](resource-receipt.json) SHA256 `d6fc9cdd50861f6ec50fefda69ae0277e02ea8f8ffc3f462e4c17bc4240efdcf`. The final scoring process used 21.154 CPU core-s / 21.270 wall-s / 709,337,088 bytes peak RAM / zero swap. All score-failure and prep allowances are included in T's cumulative 1,313.876 CPU core-s, 1,335.145 wall-s, 940.779 GPU lock seconds. Total A+H+T GPU 1,842.884 s (30m42.884s) of 3,780 s, 0 of it from scoring. The read-only historical match verification adds 6.208 CPU core-s and no GPU.
