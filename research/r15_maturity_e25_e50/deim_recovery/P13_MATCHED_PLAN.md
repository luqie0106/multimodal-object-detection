# One exact P13E2 H600 maturity follow-up, CPU preparation only

Primary concern: is there real pool utility even while early endpoints lose
native AP? Only the same frozen pipeline is informative. The existing mature
P13E2 source is **R12 DEIM-Native-Final**, SHA f2470b02…, slot weight 2, so
neither early bank may be compared as a pure maturity change against original
REF. Use actual R15 E100 as its own substitution/append comparator:

|Fixed arm|Only allowed difference from replayed P13E2|
|---|---|
|REF|None; exact 25 source rows, weight 42.5, frozen official H600 AP|
|REPLACE E100 / E25 / E50|Replace the original R12 DEIM-native slot with one endpoint, weight unchanged at 2|
|APPEND E100 / E25 / E50|Keep every original source and add one endpoint at fixed DEIM weight 2 (historically frozen R15 independent add weight); new total 44.5|

This reports seven arms, never duplicates a stage or gives two R15 generations
separate votes. Compare each arm to REF, then E25/E50 vs E100 **within the same
recipe** for the actual maturity question. Same H600 600-image truth, ten AP
thresholds, original nms70 ingress, WBF75, fixed S0 RealCredit and bypass rules,
NMS90/top100, original 364-scene paired interval. Do not combine evidence with
the single-model table or extrapolate noisy AP direction to current online
61.8. No Test1000, no new geometry or calibration, no RF, no S0-to-SAM claiming.
General rationale for a fixed early+late same-lineage fusion is retained, not
newly tested by these single-endpoint replace/append arms.

The original measured canonical E6 and LB replay consumed ~498 CPU-s (six
arms) / ~640 CPU-s (eight arms), both pools sharing H600. One P13 and seven
arms therefore expects ~560-650 CPU-s, plus transfer/guard margin; propose
**CPU 14 core-min, active wall 18m, RAM 4 GiB, original CPU6 (one physical
core/one numerical thread), zero swap/GPU**. The original GPU+CPU efforts
consumed ~302.5 CPU-s across both attempts, preflights and native Mac scoring,
leaving roughly 897.5 seconds under the unexpanded 20-core-minute ceiling;
14 total modern pool arms would not fit responsibly, so P2 not launched.
Resource amounts are relative to the now completed endpoint export stages.

Exact canonical source is prepared on TX; Mac has part of the legacy assets
but not a matching mature C3/C4/Best/R45/credit-head input graph at audit
time. Do not substitute V09 or native AP for this exact P13 result. Await
owner/parent scope and a confirmed isolated safe CPU6 slot. Protect ongoing
B formal training: no overlap unless resource planner approves actual
headroom and same CPU throughput/IO noninterference, and resource guard must
stop the sidecar rather than alter B. No live enqueue or CPU replay issued
by preparing this file and the score driver.
