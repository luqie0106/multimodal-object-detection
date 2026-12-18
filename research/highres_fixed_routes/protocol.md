# 1280 equal-clock: fixed mature replay before reading AP

Freeze 1280-clock 7569 updates, parent 3bf95f4e…; endpoint a55e9624…, normalized H600 cache 39c84f54…. No other weights, 1024-clock and equal-matched assets left unchanged. The earlier ECDet ×2 swap is historical, not retuned.

1. ADD2: keep both frozen pool heads, slots, weights/side routes; append one 1280 stream at ×2 (same direct budget as existing ECDet), original WBF .75/NMS90/Top100.
2. XFinal4: fixed replace alternate **XFinal ×4**, designated replacement slot in the V16 mature manifest (DEIM/R28). Keep the incumbent ECDet×2 slot and all other inputs/weights. No competing replacements tested.
3. LATE1: look at original model NMS70 cache only. Native score ≥.50 fixed, same class IoU <.70 against every existing anchor row; anchor coordinates/confidence unchanged. Score candidates exactly using original side-branch scaling ×2/total weight and existing per-fold frozen RealCredit. Select at most one, only if its resulting confidence outranks the last occupied anchor row on full frames, then official Top100. This tests cautious retention of native geometry; neither raw confidence ≥.50 nor higher resolution guarantees high IoU.

Both mature pools must reproduce their exact entire original reference rows before comparing. Exact official 600 image / 4,028 GT frozen mature rank/NMS90 stage, **not** SAM/RealHS production. Ten IoUs, paired scene resampling, fold deltas, gained/lost matches; no AP fitting/sweeps, no Test1000 reads. One CPU sidecar under existing guard, core6/≤4 GiB/zero swap, hard 900 wall seconds; no GPU or production queue edits.
