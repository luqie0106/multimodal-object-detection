# L E6 + B E10: four frozen mature-pool append arms

**FINISHED_EXACT_ALL_ARMS**, 2026-12-18 20:03:03 Beijing. The independent
CPU unit terminated normally. No GPU, detector reexport, model fitting,
parameter changes, Test1000 access, queue changes or production.

## One canonical comparison

Preserved original C3 ×4 (and all other original direct, witness and
bypass roles) in every arm. Two historical runs had genuinely different
reference configurations: L used the real-IR Train1400 bank while B's
previous C3 replacement used the older RGB-only ECDet bank in the same
×2 slot. These are not interchangeable despite matching P2E2/P13E2 names.
Neither historical set of AP values was mixed into this experiment.

Pinned the existing IRX Real P2E2/P13E2 mature context and scorer used for
the previous E6 append evaluation, closer to the current competition
reference. The same CPU interpreter, historical bank/source digests,
original realization and whole-image scene pairing were retained. Both
REFs were re-run exactly pointwise, class, coordinates, score and order,
for all 600 images; both old official AP values were then reproduced
within the original 1e-8 numerical check. L's prior append scores also
reproduced without display rounding.

One previously sealed Co-DINO Swin-L E6 bank (actual NMS70 ingress row count **78,773**) uses the original post-SoftNMS,
confidence .001 plus NMS70 ingress. Co-Deformable-DETR Swin-B E10 uses
its independently sealed same-forward raw Top300 bank and original
NMS70→WBF .001 ingress (**144,075 after NMS70**, before WBF cutoff).
Their upstream bank interfaces are not assumed equivalent; both preserve
their actually proven interfaces. Each new stream is a single independent
WBF input with weight 2, not two copies, fitted credit or extra
witnesses. LB appends L then B, fixed order. Counts 25/26/26/27;
total weights P2 38.5/40.5/40.5/42.5 and P13 42.5/44.5/44.5/46.5.
Ordinary frozen WBF and raw bypass normalization use actual total weights,
not artificially equal budgets. No SAM or final production stage.

## Scores and joint effect

Percent for AP; change and intervals in percentage points. 95% bounds
are nominal, using the same 600 draws of 364 whole scenes; these two
pools are not independent datasets.

| Pool | Arm | mAP50–95 | Δ vs REF | 95% scene interval | AP50 | AP75 | AP90 | AP95 |
|---|---|---:|---:|---|---:|---:|---:|---:|
| P2E2 | REF | 60.37647 | — | — | 85.17479 | 65.50160 | 28.81901 | 9.83327 |
| P2E2 | L ×2 | 60.50502 | +0.12855 | [+0.00328,+0.24541] | 85.26440 | 65.38317 | 28.90736 | 9.84111 |
| P2E2 | B ×2 | 60.44804 | +0.07157 | [−0.20531,+0.19749] | 85.23430 | 65.61387 | 28.90807 | 9.77770 |
| P2E2 | LB ×2 each | 60.53413 | +0.15766 | [−0.08627,+0.29938] | 85.30848 | 65.56239 | 29.02272 | 9.95769 |
| P13E2 | REF | 60.46408 | — | — | 85.17716 | 66.15723 | 28.54931 | 9.87161 |
| P13E2 | L ×2 | 60.51336 | +0.04928 | [−0.02414,+0.16367] | 85.19162 | 66.23283 | 28.56511 | 9.86208 |
| P13E2 | B ×2 | 60.44841 | −0.01567 | [−0.17831,+0.08380] | 85.23549 | 66.25610 | 28.48997 | 9.90105 |
| P13E2 | LB ×2 each | 60.52374 | +0.05966 | [−0.09662,+0.20423] | 85.17566 | 66.30090 | 28.58590 | 9.95836 |

| Pool | LB − max(L,B) | 95% scene interval | Folds positive | LB−L−B+REF | 95% scene interval |
|---|---:|---|---:|---:|---|
| P2E2 | +0.02911 | [−0.19097,+0.13818] | 2/5 | −0.04246 | [−0.14808,+0.12615] |
| P13E2 | +0.01037 | [−0.19330,+0.12412] | 3/5 | +0.02605 | [−0.06908,+0.12699] |

L is the higher single arm at both full-pool points. The paired LB−max
comparison recomputes that maximum within each common scene draw and
fold; it is not an independently chosen subset or adjusted claim of
significance. Full per-class scores, gain/loss and folds are archived
in the [verbatim calculation receipt](LB_E6_E10_RECEIPT.json).
The gain over L is only 0.01–0.03 pp, smaller than its uncertainty,
even though AP95 diagnostic points rise with LB on both pools. B alone
changes sign between pools; interaction also changes sign. These
results don't establish useful additive synergy for current production,
but don't negate B's raw information or separate training value.
If authorized for only one production test on a cost-benefit basis,
prefer the already-prepared fixed L-only ×2 arm (lower inference cost,
most reliable direction), not a larger weight, slot replacement,
ratio search, or automatic promotion of LB. No formal production
inference or selection was performed here.

## Resource and provenance

Canonical release code: c6f25736e801881bac132e2fcf9420d65a069669.
CPU sidecar used the existing shared reserve on physical core 6,
single numerical thread, nice19, idle IO, GPU masked, 5 GiB hard cap
and zero swap. Engine terminal 637.701 core seconds, 638.174 seconds
wall; systemd total 639.938 core seconds / 640.457 wall. Peak memory
2,462,789,632 bytes (2.294 GiB), 17,322,716 new bytes including local
ledger, zero swap and GPU. True service terminal success, main/control
PIDs zero. No interrupted or restarted work.

Actual terminal JSON SHA256:
ca2b9b4eaea77d653b91bde1a5738db7fd3e581ce027b601e1856cf8387cfa93.
The new private branch only stores code, the report and aggregate
receipts, never weights or candidate caches. Existing inputs and
production baseline were retained without reopening Test1000.
