# R22-R H1 | Locked H600 transfer: PASS

Scoped to the same three A700 fold detectors F_A, R_A, D_A and the fixed P3 WBF rows. The original B700 positive development result transfers to H600 in this contract. **It does not establish an improvement over the mature strong pool or a competition gain.** No H2/H3, M/C or other experiment was run. No Test1000, detector training, H600 fitting/selection or changes to main/production/R20–R21.

[Pre-results protocol](PROTOCOL.md) and source commit `3bff2c10ddac8a0d47def503e61801bdd0a3c9d9`. Exactly one all-B700 HGB and one monotone control fit; head file was persisted and hashed at 23.91 s model-wall before H loading, SHA256 `1138b6ca833474409d5caeedd767666436280b1978a738bc3fc8174873348e5f`. B W0 recomputation matches the earlier receipt to less than 1e−8 pp. [Lock and B inputs](evidence/heads.json). Existing R20 H candidates exactly match source SHAs; traced WBF differs from native by 0, and all 34,099 H rows with a D member join the same-row FDR sidecar. 60,000 candidate rows in all arms, fixed coordinates/classes/seats. No second cutoff, NMS or other score mechanisms. Evaluation used competition strict-recall AP101 and fresh score-dependent one-to-one matching.

## Results
Score in %, differences and paired intervals in percentage points; bootstrap has 600 scene draws. Every gate passed.

| Scope or metric | W0 | R22-R | Difference | Paired 95% interval |
|---|---:|---:|---:|---:|
| H600 mAP50–95 | 52.447913 | 53.148726 | +0.700813 | [+0.330941, +1.310569] |
| AP50 | 77.790104 | 78.824026 | +1.033922 | [+0.44754, +2.00535] |
| AP75 | 55.594576 | 56.184609 | +0.590033 | [+0.11983, +1.41245] |
| AP90 | 22.230400 | 22.828831 | +0.598431 | [+0.22464, +1.33177] |
| AP95 | 9.400178 | 9.669883 | +0.269705 | [−0.52269, +1.65198] |
| A700 shared scene (229 images, 105 scenes) | 60.295754 | 60.402065 | +0.106311 | [−0.920656, +0.702321] |
| B700 shared scene (226 images, 127 scenes) | 48.615722 | 49.266942 | +0.651220 | [+0.196832, +4.755060] |
| A/B-new scenes (145 images, 132 scenes) | 46.589241 | 47.886463 | +1.297222 | [+0.297530, +4.575636] |

Monotone exactly equals W0 (also each bootstrap/fold), so the learned-vs-monotone contrast equals the learned-vs-W0 contrast. All five historical H scene folds are positive (+0.1866/+0.2405/+0.6518/+0.0599/+0.6094 pp), and delete-one-scene estimates range +0.6497 to +1.0083 pp. The full set's twelve class mAP point estimates are positive. The actual net TP difference is zero at every class×IoU threshold, so the gain under fixed seats is from changed ordering, not observed extra recall or changed geometry. AP95 remains uncertain. This comparison does **not** isolate the incremental contribution of a particular feature/family. On H, 568/60,000 absolute class ranks exceed their B training-domain maxima, mainly uav and ball; no rank rescaling was applied.

A/B-new means new scenes specifically relative to the detector training split and B head fitting, not a fresh project-level holdout. The positive readout is evidence against the overall effect being limited to B-shared scenes, not a precise new-scene effect size: no tricycle GT in this stratum, only two boat, three uav, and nine ball GT; ball and uav account for +0.875 pp of the +1.297 pp point estimate. The usual twelve-class official average is retained (unsupported classes contribute zero). Full metrics, class counts and distributions are in [result.json](evidence/result.json).

## Receipt and stop
TX `~/projects/mmd/runs/research/r22-r-h1-20261215`, single attempt, unit `mmd-r22-r-h1-20261215.service`, 19:47:35–19:48:28 Beijing, exit 0. Cgroup 53.495508 core s, 53 s apart by integer UTC+8 timestamps; /usr/bin/time 53.53 s, max RSS 1,056,556 KiB, cgroup memory peak 714,211,328 bytes, zero job swap, one pinned CPU and GPU zero. Saved score-bank SHA256 `25eaef4cf48e2e689810a4922312905dbd8aa1a62bb7dd9bb7dea6da03ca34c9`; no fitted weights or per-image cache committed. Resource receipts and source hashes are in [evidence](evidence/).

Stop here. For a later separately authorized H2, verify all three homologous Train1400 inputs and the exact R28 XFinal same-row sidecar first. H3 requires a different admission contract and a defined replacement, not a second credit multiplier after RealCredit. Apply Agree20 at most once, and report any HS-induced slot changes separately from a fixed-seat ranking test. Never use H600 scores from H-trained Full models as independent generalization evidence. No automatic migration or production.
