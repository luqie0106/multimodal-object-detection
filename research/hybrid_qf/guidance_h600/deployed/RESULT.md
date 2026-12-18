# B2 GUIDANCE: locked H600 mature dual-pool S0 replay

**Formal computation complete.** Queue #126, service exit 0, terminal `FORMAL_COMPLETE`. Compare the no-training GUIDANCE reserve with the same Dense1400 native stream at the exact same +2 slot. Recommend archiving the mechanism, not transferring to production: the positive full-pool points versus REF are mostly present in the ordinary added Dense stream.

| H600 pool | REF mAP50–95 | Dense native ×2 | Dense GUIDANCE ×2 | GUIDANCE minus REF (pp) | GUIDANCE minus native (pp), scene-paired 95% |
|---|---:|---:|---:|---:|---:|
| P2E2 | 60.376470% | 60.423818% | 60.423369% | +0.046899 | −0.000449 [−0.019358, +0.017342] |
| P13E2 | 60.464079% | 60.525202% | 60.529482% | +0.065403 | +0.004280 [−0.004287, +0.018125] |

- P2E2 GUIDANCE minus native AP90/AP95: −0.001055/+0.002723 pp, at the strict two thresholds new/lost matching counts 1/1 and 0/1. P13E2: +0.011541/+0.000043 pp, new/lost 1/0 and 0/0. These are not separate vetoes; they show little additional realized strict localization.
- Full H600 has no Dense-training image overlap but **only 145 images in scenes absent from Dense Train1400**. GUIDANCE versus REF on these 145: −0.111168 and −0.230205 pp; versus same-slot native: +0.013927 and +0.011338 pp. The 229 newly exported images contribute zero to this unseen-scene slice. P2E2/P13E2 share the same H600 and are not independent replications.
- Both installed REF arms replayed exactly on 600/600 images. Same-parent Dense native control exact 600/600. Reused 371 and added only 229; both first-32 gates passed. Real credit fixed fold-specific R6/R7 TransferExpanded. H600 S0 only: no SAM, Agree20, HS, Test1000, training or fitting/tuning on H600.

## Resource and seal

| Accounting | Actual | Authorization |
|---|---:|---:|
| GPU lock | 102.685346 s; clean GPU exit verified | 360 s |
| CPU, including preparation | 570.250630 core-s | 840 core-s |
| Wall, including preparation | 571.265213 s | 1,500 s |
| Host RAM peak | 5,226,151,936 bytes | 6 GiB |
| CUDA reserved max | 570,425,344 bytes | 4 GiB |
| Added disk | 50,214,740 bytes | 0.35 GiB |

Both GPU production components and CPU replay exited 0. Native reserve did not use a learned head. The pre-run compatibility patch provided aliases for unused eager imports; no evaluator was constructed there and no dependency installed.

- Formal protocol: `fd289c6`. User authorization: `Sentinel_395f146efc9881919b696e323f60c415` (as recorded in terminal).
- TX paths relative to project: `runs/research/hybrid-qf-b2-guidance-h600-20261218a/result/`.
- `complete.json` SHA256 `d489bae266dd2358ebce23cc0cbb7a71ab2f776b843879c67b8e09d360b10181`.
- `metrics.json` SHA256 `e0037a2ec6688c554ac1b2eca6ac6caf6399ffe3a268fb2254d06a3d9c61909b` contains all ten thresholds, per-class results and scene-fold statistics.
- Canonical 600-image candidate seal `2c8acb79cbd65e509808d20115b5358a24f7b9b311ccce63454a29642c22b9ef`; native control seal `7d04d5ace72937646ef5ff43c8e89c787a544c17795c795a788204de56a35400`; S0 prediction seal `fef83aed259ccc1928830d8d7191a3f0b0425d508723aea06fc4459926b71b28`. Raw candidates and predictions remain on TX.
