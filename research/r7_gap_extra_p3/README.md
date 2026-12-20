# R7-GAP-P3: additional spatial supervision for shared geometry misses

CPU-only evidence; training and scoring are not authorized or run. The new
mechanism is an independently supervised, exportable encoder proposal branch
on frozen H2-X E10, not moving an existing decoded box or replacing a stock
positive. Its point is to create a different candidate path from unchanged
native memory, not to add pixels, invert an old negative or tune inference.

## Exact input and comparison

A700-only F_A/R_A/D_A banks genuinely withheld B700 scenes. The prior frozen
census has 199 same-class misses at .50: 169 have no raw candidate reaching
.50 regardless of class, 30 are separate geometry-present/class issues.
Only the 94 already matched within image/class/scale gap-control pairs
(58 B images/40 scenes) are used. The other 75 geometry misses receive
no "hard" mark in this paired candidate; A700 cannot be marked with
unverified reverse forecasts. B700 is a training source here, never a
post-fit evaluation domain. No request to read H600/Test1000 in the prototype.

The experiment uses the original H2-X 1024 square-resize prior generator,
P3 stride 8 with row-major 128x128 grid, eps=.01; 15,876 native valid cells.
The frozen old metadata resolver is imported verbatim, normalizing the
independently checked B-to-Train1400 identity's original area-resize back
to plate-independent normalized geometry before the native 1024 warp.
A cell's "footprint" is its geometric 8px tiling square, **not** proof about
the backbone's receptive field. Exclude padding/invalid/native-margin
cells and any positive-area contact with a second official GT, even of
different class. A point that only touches at a mathematical edge doesn't
count. No row can belong to more than one GT; equality tie is native row ID.

- Both policies keep the one nearest valid exclusive inside-center cell per
  object as the **diagnostic ordinary auxiliary baseline**. It is a new
  head's center policy, **not original H2 Hungarian ownership, a count of
  exact historical H2 positives, or FCOS center-sampling**. The actual
  existing H2 box branch, scores, and all query/DN/positive assignments are
  unchanged by design.
- Strict comparison: legal unused extra centers actually inside own target.
- One selected candidate: use all **unassigned 8px cells overlapping exactly
  one GT**; rank inside before outside, then decreasing intersection area,
  center distance, stable native index. Keep at most two per paired object.
  Within each hard/coverable pair assign the min of their availability.
  Paired alternatives are not the same cells, and neither displaces any
  baseline auxiliary center, same-image matched target or secondary GT.

All choices follow geometry+archived Train1400 only, not evaluation data.
This nested strict vs footprint CPU support check is not an AP arm, width
scan, or authorization for a second training policy.

## Measured real coordinates and unit-path effects

| From original 94 hard/control pairs | Strict center | Exclusive footprint |
| --- | ---: | ---: |
| With at least one matched extra in each arm | 46 | 68 |
| Of these, both can receive exactly two | 38 | 62 |
| Total extra positives per arm (equal by construction) | 84 | 130 |
| Affected images / scenes | 42 / 29 | 50 / 35 |
| Hard GT with matched extra but no ordinary auxiliary center | 0 | 9 |
| Hard GT with zero eligible extra after geometry/conflict exclusions | 29 | 17 |

Of the 130 matched hard extra cells, 23 have centers outside the GT
(the control has 36). Before an equal-dose check, 11 hard GT without
old center admit an extra footprint point; 9 survive pairing. A different
set of pending/paused jobs may not redefine the cohort. 61 of the hard
GT have at least one candidate testing real contact with another GT;
such conflicts are excluded, not labeled background. No auxiliary stock
cell eviction, positive-cell sharing or cross-target alias; horizontal
flip kept matched dose for all 94, not necessarily the exact ranked cell
on a geometric tie. The test verifies exact prior generator and coordinate
transform, not learned native encoder outputs or phase-independent AP.

Cloned detached classification/box tensors fed *real chosen coordinates
with synthetic features* had grad L2 1.647 and 4.652; the frozen test
producer was bitwise unchanged and received no gradient. The fixture is
not a full detector/optimizer/EMA restore, not a learned prototype AP,
and it does not demonstrate any new correctly detected objects.

TX canonical Fusion, CPU5 (sibling13), single thread, nice19/idle I/O,
no PSI gate. Successful 3.83s wall, 3.77 CPU seconds including imports,
peak 788,300 KiB, zero swap/GPU/output on TX. Initial missing-json context
1.27 wall/1.19 CPU; retained. Combined 5.10s wall/4.96 CPU. No image or
model-weight payload, GT outside Train1400, H600, Test1000, or score opened.
Primary hashes and exact old resolver dependencies in SHA256SUMS,
engine_probe.py, and bundle.py. Only aggregate receipts go to source.

## Scientific separation and one proposed experiment

Co-DETR's paired evidence supports **testing** one-to-many supervision
([primary ICCV paper, Table 9](https://openaccess.thecvf.com/content/ICCV2023/papers/Zong_DETRs_with_Collaborative_Hybrid_Assignments_Training_ICCV_2023_paper.pdf),
[official code](https://github.com/Sense-X/Co-DETR)). We do not reproduce
it or inherit its gains. ATSS instead matches adaptive candidate statistics
([primary CVPR paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Zhang_Bridging_the_Gap_Between_Anchor-Based_and_Anchor-Free_Detection_via_Adaptive_CVPR_2020_paper.pdf),
[official code](https://github.com/sfzhang15/ATSS)); PAA uses learned
loss-mixture assignments and predicted IoU
([primary paper](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123700358.pdf)).
This experiment takes none of their weights, code or additional data, uses
no current-prediction difficulty and makes no COCO-to-project AP claim.

- Unchanged H2-X native cardinality, heads, state and full output. Prototype
  distinct from HQA (reassigned already-selected final query for .75 gaps),
  FCOS P2 and RPN-swap (different feature/sampler), and prior
  [Dense POS-to-decoder](https://github.com/luqie0106/multimodal-object-detection/blob/bd88d3d2faea13b706dd321c285645d591a9b52f/research/dense_positive_query/PROTOCOL.md):
  that used broadly supervised positive sites to make training-only extra
  decoder queries, which were discarded at inference. Here the emitter is
  a separately exported native **pre-Top300 P3** head with deterministic
  target-specific additional spatial examples on genuine geometry misses.
  [Past Swin-B ATSS / RoI ADD2](https://github.com/luqie0106/multimodal-object-detection/blob/e5bbb15d58aa035a2a3e0076d0e99d74dfa30684/research/codetr_swinb_route_b/aux_add2_review/README.md)
  produced largely neutral/negative mature pools; that is real risk evidence,
  not proof that differently supervised proposals bring nothing. No shared-vote
  increase is used to conceal correlation.
- Frozen, detached E10 backbone/encoder + same stock H2 projection. Fork
  two identical small P3 enc_score_head/enc_bbox_head clones from the same
  original E10. Each arm shares one parent feature extraction per image and
  the same fixed whole Train1400 sampler, geometry and ordinary auxiliary
  P3 positives; matched extra positives go to HARD or COVERABLE. Use matched
  negatives drawn deterministically from actual valid cells whose footprints
  touch no annotated GT; keep offsets, flags, negative identities/dose and
  all other training settings equal. Only one whole 700-update pass (B2)
  per cloned head, preserving 130 extra labels per arm at the archived
  normalize/flip contract. Exact cloned native-head control, loss/optimizer
  integration, expected current augmented pairs and gradients require the
  subsequent real-path preflight; no mature architecture run is assumed.
- New native proposals export separately, with no GT, and get an identical
  candidate budget/calibration in both arms. Use same explicit source
  lineage and original H2 bank in a fixed C3 role, preserve original locked
  scores and source vote, default safe class-wise duplicate separation.
  Exact mAP50-95 HARD vs COVERABLE and unchanged parent on both fixed pools,
  with prospective raw geometrical recoveries, class-confusion and eventual
  post-pool real matches as secondary evidence. No additional AP75/solo
  veto and no shopping in H600. Actual merging formula and formal scoring
  I/O require frozen companion ingress before asking to run. Choosing the
  footprint variant on Train1400 support does not guarantee positive AP.

At true previous H2 two-view 600 images in 308.48s, 1,400 training views plus
1,200 shared evaluation views extrapolate to 668s (11.14 GPU minutes) for image
forward work; cloned head/BC1 I/O and exact release yield estimated
14–17 GPU min, proposed hard 20 GPU min, CPU 24 core-min, service wall
32 min, 8GiB RAM, 6GiB reserved, 0.6GiB additional disk, no swap. No one-time
actual end-to-end duration yet. Train and scoring not enqueued; preserve
current FIFO. A real preflight must validate H2 forward row alignment,
stock-bitwise output and full candidate serialization as the next
engineering deliverable, not spend GPU before a separate owner approval.
