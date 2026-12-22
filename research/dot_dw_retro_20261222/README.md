# D/W retrospective and sensor falsifier, 2026-12-22

These are newly computed audits of existing native/cache and checkpoint assets. No detector, fused scorer, training job, or Test1000 was run again for them. The experimental primary score remains the fixed two-pool H600 mAP50–95; raw geometry or target-aware diagnostics are not deployment evidence.

## D: actual high-IoU geometry and transfer

The stride-4 T branch beats the matched low-pass S branch in overall mAP (+0.15565 / +0.01483 pp), but relative to ordinary O at E12 it is +0.11479 / −0.03572, and relative to source E10 +0.08501 / −0.08233. On 145 new images T−O is +0.19240 / +0.07837 pp; T−E10 is −0.09491 / +0.02069. This is not a robust double-pool/net improvement over the ordinary baseline. See [the formal results](../dot_d_spatial_20261221/FINAL.md).

For the raw audit, each arm contributed its native id/hflip top-300 rows before NMS, with the existing .001 floor, using the actual source hash. We count a same-class or any-class box geometrically crossing an IoU threshold versus the same target in the other arm. We then intersect changes with actually new one-to-one official winners in each pool. Strict old cohorts are fixed E10 double-pool official hits at .75 and double-pool failures at the high-IoU threshold: 1,024 targets at .85 and 1,808 at .90.

| Contrast, cohort | Raw same-class new/lost at .85 | Raw same-class new/lost at .90 | .90 final new/lost P2E2 / P13E2 | Raw-new .90 also new official TP |
|---|---:|---:|---:|---:|
| T−S, all | 91/84 | 85/78 | 8/10 and 10/8 | 0 / 0 |
| T−O, all | 92/85 | 81/95 | 8/9 and 4/8 | 0 / 0 |
| T−E10, all | 113/129 | 106/139 | 10/14 and 10/24 | 2 / 1 |
| T−S, old strict cohort at each cutoff | 41/41 | 61/51 | 1/2 and 1/2 | 0 / 0 |
| T−O, old strict cohort at each cutoff | 46/39 | 48/68 | 2/3 and 1/4 | 0 / 0 |
| T−E10, old strict cohort at each cutoff | 58/63 | 80/82 | 8/0 and 7/0 | 2 / 1 |

The “T−E10” strict cohort has no losses by construction (everyone missed by E10 at that cutoff); other arms can lose already converted targets. At .85 versus ordinary O, final overall 19/12 and 14/20, and raw-new official conversion 0 and 1. At .90, T−S class-independent (any-class) geometry is 88/96 despite the same-class +85/−78, so the latter is not proof of net new box geometry. For small objects (1,365 annotation boxes, normalized area <32² px at 1024 long side), T−S is 40/27 at .85 and 28/25 at .90 raw; neither .90 pool converted any of those T-only raw wins. The two scores use the same native stream, not independent training replications.

### Did D have too little time to learn?

The last projection started at zero. The T projection EMA weight RMS was 0.00000312 at step 7,032, 0.001512 at E11, and 0.002966 at E12 (S: 0.00000312 / 0.001484 / 0.002933). T E11→E12 changed by RMS 0.001671, and inference witnesses 1,200 real auxiliary calls with max hidden residual 0.0981 (S 0.0954). The instantaneous T projection RMS grew only about 9.6% late (0.004031→0.004418), much less than the late EMA growth (about 96%); EMA catch-up should not itself be read as accelerating learning. An E14 comparison would use identical state/EMA readout semantics. This rules out a silent/unchanged head, not a learning-rate or dose limitation. It does **not** establish saturation or a monotone dose-response, because only E12 is blind-scored for this intervention. Training losses are model losses and not H600 AP.

An interpretable E14 dose experiment would require **O, S, and T from their own pinned E12 states, each +1,400 successful updates**, preserve original 35k main scheduler and AdamW, and carry the post-E12 auxiliary floor continuously (no reset/warmup). Keep E13 independently verified and blind-export the three E14 endpoints once. Every newly matched arm must continue the same original sampler/restore semantics, B2 and original input. No exact ordinary E14 was found in the known continuation’s accepted E11/E12 bank. Existing D train 777/779 sec and export 314/311 sec support roughly **55–60 GPU minutes**, CPU score ~12 minutes and at least ~5.2 GB decimal epoch states for current six E13/E14 checkpoints, plus native banks/working space. This matched experiment is not a ≤30 min new mechanism and has not been started. E13 alone with all three full exports would still be roughly 35 minutes. Do not claim longer training could not help; current evidence does not justify the cost relative to other ideas.

## W: true small-object targeting versus displaced control

[Independent W report](w-retro/REPORT.md) used sealed W native banks and official per-GT caches. T−O overall −0.00962 / −0.14873 pp; S−O +0.01000 / +0.02793; T−S −0.01962 / −0.17667. This contradicts a claim that all fixed deformation is bad. T and S do not have identical pixel crops, spatial focus, or transformed annotation scales for individual boxes, so neither supervision harm nor train/inference domain-shift can be singled out.

For small GT, T−S .90 raw same-class +46/−36 became official +8/−9 and +4/−9; the raw-new ∩ official-new count is one per pool. At .85, raw +49/−60 becomes +14/−14 and +10/−10. T−O .90 small raw +41/−30 becomes +6/−2 and +4/−8, with only two and one raw-new rows realized. No W extension or package is recommended.

## Novel CPU negative: depth-observability components

We separately test acquisition/no-acquisition topology, not raw depth values, range gradients, RGB, adjacency, or a frozen detector’s coordinates. Fixed native uint16 zero/nonzero components with shape-preserving same-image mirror and half-frame translation controls were compared on the old Train1400 B700 cohort. Among 700 images, 647 had native 16-bit depth; across 30,169 proposals the two aligned component generators combined reached **6 / 5,296** GT at .50, vs 4 and 3 for the shape-matched position controls. No aligned or control target reached .75 or above. **0 / 169** historic raw-geometry-absent GT were covered even at .50 (159 had native depth). These tests reject the bounded simple hole/island proposal mechanism, not all possible use of depth-validity information; no GPU is recommended.

### Reproducible aggregate artifacts

- [D native geometry × winner transfer](native-audit.json) and [script](d_native_audit.py).
- [D auxiliary checkpoint dynamics](aux-audit.json) and [script](d_aux_audit.py).
- [W small-target report/aggregate](w-retro/REPORT.md).
- [Binary depth observability](depth-validity-probe.json) and [script](depth_validity_probe.py).

No raw images, labels or candidate rows are in this branch.
