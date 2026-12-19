# P2 MEDOID: resume after the real audit serialization error

Approval: `Sentinel_47898b6db79c8191aedd2854f9e226e9`. This is the single same-design recovery from the approved LB 61.8 RealHS P2 MEDOID, not a new treatment or a retry of Swin-B E20. The failed #167-R1 receipts and its artifacts remain immutable. Original 61.7 and 61.8 are both retained; resulting package is a separate offline package.

## What ran and is being reused

- #167-R1 proved all 1,000 original LB final TXT byte-exact through original SAM33/Agree20/HS, then all 1,000 actual LB S0 arrays / 100,000 rows via frozen 28-source trace, including first 32 exact vendor WBF assertions. It reached `LB_EXACT_S0_MEDOID 1000`. The fused result was written atomically before the failure.
- Prior complete/service receipts are `b698aeef0…` / `118f4869…`, exact trace log `d82cdcb9…`, original final anchor proof `0efc526e…`, and sealed treatment S0 `2c55ab48…`. Read-only direct comparison to pinned LB S0 `53a76734…` confirms unchanged category, score, order and seat count across 100,000 rows, with 3,662 changed geometries across 844 images. Prior stage used zero GPU.
- The old `fixed-seat-audit.json.gz` contains only the first row prefix ending in `"agreement":[`. Its gzip footer/CRC can succeed, but JSON is incomplete: old medoid's NumPy `int64` appeared in the first agreement count. This is not a scientific or production result and not valid audit evidence by itself.

## Fixed recovery

Old `medoid` decision math is unchanged. The log-only indices and two agreement counts are explicitly converted to native `int` after selection. Audit is written atomically only after deterministic gzip serialization, fsync and successful close. The exact prior full anchor and immutable treatment S0 are reused, without any new final anchor replay or detector call.

The audit still needs all 3,662 exact witnesses, which were never durably written. Only for the known changed classes of the 844 images, call the original `P.predict` source assembly and intercept its WBF with untouched within-class source order and weights. WBF clusters are isolated by class. Terminate the call there, before RealCredit, bypass/Top100, NMS or output selection. Require each changed original exact category/geometry to select one WBF cluster (ambiguity stops), its same frozen Medoid to yield the exact sealed proposed seat, and the first actual formerly failing NumPy count to reproduce the legacy `TypeError`; the fixed JSON must match every byte of the interrupted prefix and finish successfully. The old source and both anchors are rehashed. No coordinates, classes, selection, scores, margins or tie behavior are altered. Any unexpected mismatch stops before SAM. After lineage is complete, resume the previously frozen exact-match prompt plan, changed-prompt SAM only, and original Agree20/HS/Top100, CRC and complete 1,000 TXT validation. No automatic submission or retry.

## Dispatch and accounting

A single ordinary append at tail by the queue owner, no rewrites of #167/#167-R1, no preemption or simultaneous GPU use. Requires confirmed prior actual failed unit inactive/PID0, pinned receipt and exact source, a unique genuine current row, and all prior logical rows terminal. Uses the existing host and GPU guard, 9 GiB/no swap, no CUDA allocator 4.6 GiB hard cap (telemetry only). Overall hard caps unchanged: CPU 1,440 s; service wall 1,920 s; GPU lock 600 s; disk 0.40 GiB. Prior cumulative CPU 322.168062 s, wall 332.252337 s, GPU 0; including targeted checks the conservative debits are CPU 328 s, wall 338 s and disk 6 MiB. Remaining before service overhead: CPU 1,112 s, wall 1,582 s, max GPU 600 s, disk 423,205,273 B. Present data access touches only authorized frozen production inputs for exact once-only finishing. No alternate arm, change of parent, retraining, fit or online score optimization.

The independent reader review additionally requires the SAM/geometry consumer to verify the producer success seal, both exact source pins, complete lineage gzip SHA and exact 844-image/3,662-row schema after re-opening the file. A valid gzip of truncated/wrong-count JSON is not accepted.
