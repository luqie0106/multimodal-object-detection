# B E10 native auxiliary heads: independent one-shot addition

**Question:** Does an auxiliary detector still help a strong existing pool
when the usable Q32 query branch keeps all its old weight? The prior Q32/
ATSS/RoI fixed-total split shrank the query branch and does not answer this.

- Input: one previous B E10 H600/600-image inference, original L E6
  candidates and old mature pools. Pin Q32raw, ATSS, RoI, previous
  precision-arm result and scene-indexed arrays by byte digest. Retain
  L ×2 and Q32 ×2. Compare **+ATSS ×2**, **+RoI ×2**, and **+both ×2
  each** separately against the exact frozen Q32-reference replay. Fixed
  increments reuse the Add2 precedent, no weight sweep, retuning or
  additional arm.
- Base WBF weight including L+Q32 is 42.5 in P2E2 and 46.5 in P13E2.
  One new stream adds exactly 2; both add exactly 4. Keep all old
  candidate streams, native NMS70, WBF .75, fixed side-route reads,
  OOF RealCredit, NMS90 and Top100. There is no post-filter change
  and no added candidate budget. Batch it with six independent CPU
  reconstructions, not six detector executions.
- Per pool, spot-check 16 reproducibly placed H600 images against
  entire archived Q32 prediction rows, and use the original formal
  frozen score and matching/scene bootstrap arrays, not a fresh baseline
  fit or score. Same E05 official 12-class AP grid and 364-scene paired
  600-replicate interval, no label-model fit.
- All heads share one encoder, and added streams also change WBF vote
  accounting. This practical experiment does not identify enrichment
  from visual independence or make an additive AP counterfactual;
  overlap/redundancy and score/seat changes are part of the actual
  mechanism. H600 S0 pre-SAM results are not leaderboard results.
- Supervisor: native CPU-only Linux service, physical core 6, 4 GiB,
  swap 0, CPU hard cap 16 core-minutes, wall 1,100 seconds. No use of
  Test1000, new inference, model fit, GPU lock or FIFO edit. Preserve
  each completed 30-image replay block; a GPU task takes priority.
