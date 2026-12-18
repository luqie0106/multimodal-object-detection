# Open-set V2 / Pre300: independent CPU prototype

**Status: CPU synthetic PASS; real-data integration BLOCKED by D/R receipt.**
Scope is the architecture and authorized read-only asset inspection. No formal
fit, scoring, GPU, queue, H600, Test1000, competition package, or change to the
frozen V1. This prototype introduces no runner or job spec.

## What actually changes

- D/E/R contribute up to their real top-300 query–class rows *before the extra
  NMS70 and Top100*, not all Q×C. Import the precise query identity, original
  coordinates, class and selected score from the same forward. A source query
  may have more than one selected class row; one object can occupy at most one
  seat for that source query. Three 256→64 visual projections are learned
  separately. No fake query when a source supplies geometry only.
- The same-endpoint WBF reference (at most 100 canonical rows) joins this pool
  as ordinary geometry-only candidates, **not** another detector's vote and
  not guaranteed any seats. The raw/REF path always retains float64 coordinate
  payloads; arithmetic copies into float32 do not replace them. A native seed
  also proposes a distinct continuous, valid new geometry. Both alternatives
  share class semantics and have distinct ordinal heads at IoU .50:.05:.95.
- Blocked search takes at most 8 neighbors per represented source per seed,
  now including within-family neighbors. Attention consumes sparse edges.
  A symmetric trained link compares both embeddings and actual hypothesis
  geometry. Inference uses a single stable descending score
  P(class) × mean_t P(IoU≥t | same object), with only the competition's .001
  floor. Background acts through probability mass, not a second veto. All
  100 output seats compete, with exact identity/exact byte-preserved geometry
  and learned duplicate suppression, **no fixed NMS or Top92, no source quota
  or native bonus**. Two close distinct instances may both remain. Related
  low-score hypotheses do not pre-empt a plausible alternative if rejected.
  The disabled path returns the exact original baseline data, including old
  order and types; active results are separate, never overwrite the baseline.
- Typed GD, 1280 and B2 geometry-only entrances are reserved. The V2 default
  rejects those banks, they are not a fourth/fifth training stream or an
  inference commitment. No simultaneous availability is inferred from
  separate receipts.

## Supervision

One Hungarian assignment per image on **source-query group × GT**, via the
minimum current hypothesis cost (five L1 + two GIoU cost − two true class
probability), breaks repeated source-query labels and chooses a single GT
representative. Raw and generated IoUs for a seed are measured against the same
owner, not against a separate nearest GT per hypothesis. Credibly overlapping
unmatched candidates still teach category and quality; distinguish real
background from ambiguous ownership. New coordinates get direct L1/GIoU,
including a regression-only credible raw seed when a reference wins. This does
not create a second set representative. Label sparse duplicate pairs only
when both hypotheses geometrically support their known same/different owners.
Separately rank actual ten-threshold utility between same-owner candidates,
including original-score reversals. All GT is training-fold supervision; no
matched or oracle information is a serving feature. Expected threshold utility
is **not** itself AP: global precision, recall and conflicts are settled only
by official whole-pool scoring after approval.

## Input engineering and residual risks

- D/R use [NRF pre-NMS gather](https://github.com/luqie0106/multimodal-object-detection/blob/f8e2378a86872fc2f96dfc94de15d635c7272019/research/nrf/extract.py)
  and approved #122 remainder. Original B243: D 72,687 and R 72,237 legal
  native rows. The separate
  [lineage and tester](https://github.com/luqie0106/multimodal-object-detection/blob/c23aaec6177b261cc6affc5e61e8ba213815803a/research/hybrid_qf/der_train1400/LINEAGE.md)
  and [real CPU witness](https://github.com/luqie0106/multimodal-object-detection/blob/c23aaec6177b261cc6affc5e61e8ba213815803a/research/hybrid_qf/der_train1400/v2_witness.json)
  do not certify the as-yet unsealed B457. Do not start the real model until
  D/R B243 plus B457 covers 700 official stems, disjoint by part, with
  identities and real rows verified; do not replace missing source features.
- E can reuse [R25-B FDR sealed capture](https://github.com/luqie0106/multimodal-object-detection/blob/e7fb46572f3d0335305d24eda8da0fd090ec61fc/research/r25_b/RESULT.md).
  Actual read-only witness: 700 stems, 8 scene-agnostic sampled images /
  2,400 native rows shape and same-forward row/query/witness checks; archived
  E FP32 versus old BF16 example had 0/300 same-rank exact. These are **two
  numerical endpoints**. Use E's same-forward FP32 geometry, scores and
  queries consistently. Rebuild REF* with the same D/E/R numerical endpoints
  for scientific controls, keep old REF immutable and independent. Never
  paste a hidden vector into a row merely because its index or IoU is close.
- Prototype insertion points are Bank/bind_selected, pack, OpenSet,
  training_loss and export. The smoke exercises exact-row rejection, geometry
  only masking, active occupancy and a genuine update, not a full experiment
  entrypoint. The existing lineage tester must construct full per-image banks,
  compare normalized dimensions/class conventions with one scorer, and
  refuse unmatched identities (rather than require traversal-order equality).
- Scratch tensors are at most 64×N for neighbor search; time still does
  blocked all-pair locality ranking, plus O(Nk) retained graph and per-GT
  matching. Output export uses only retained learned links and the at most
  100 selected object groups, no dense conflict matrix. Capacity test uses
  1,000 seeds / 1,900 hypotheses on a Mac, so no measured 5050 budget follows.
  Full rollout estimate must charge all three fixed arms and controls,
  CPU tails, FP32 matching, VRAM reserved and first effective steps. At
  equal input dose, benchmark actual V1 step/resource and V2 gate only
  after authority; stop if the signed wall/compute cap cannot fit.

## CPU evidence and later scientific gate (not authorized now)

Run `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python research/hybrid_qf/smoke_open_set_v2.py`.
[Final CPU receipt](open_set_v2_smoke.json): true one-step gradient/update,
100-seat occupancy, bitwise exact native coordinates; compare two close
true-object geometries with IoU .779359, one modeled duplicate removed and
both true close instances retained. A below-background category probability
with higher localization utility can outrank a nominally strong classification
candidate; a continuous box and an unchanged native box can both win; old REF
rank 1 can genuinely be displaced. The large stress case verifies execution
shape and finite outputs; these are synthetic structural witnesses, not B700
accuracy or real GPU throughput. Scratch development assertion before final
verification corrected the synthetic witness's rank assumptions, not a result
or formal experiment.

When assets and separate approval are present, train the open real, geometry
and within-image/within-family/per-class/score-band permutation arms with
identical graph/compute/folds, and score one independent REF* and old anchor
if numerically distinct. Same frozen model with pre-NMS access curtailed is a
mechanism readout, not a separately retrained comparator. Report mAP50–95,
original/new/REF selection, legal low-rank and pre-NMS rescues, net damage,
duplicate occupancy and scene-paired intervals. Main evidence is overall AP
versus same-endpoint baselines/controls, not Oracle, coverage, or a mandatory
+0.5 pp on repeated B700. No automatic production or side source expansion.
