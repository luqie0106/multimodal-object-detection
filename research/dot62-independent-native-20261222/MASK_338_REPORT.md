# #338 Mask V2 E5 class-aware local feature erasure

**Decision: archive this erasure mechanism; keep the ordinary O checkpoint separately.** Absolute append gains do not identify any advantage from targeted erasure over the equal augmentation control.

## Frozen paired design and execution

The [registered CPU material](https://github.com/luqie0106/multimodal-object-detection/blob/c2f814e1/docs/MMD_MaskV2_part_occlusion_20261221.md) froze a common Mask V2 E5 and fixed Train1400 data order, unchanged RGB view and native box path. O trains the original classification head normally; R masks the same quantity of local positive RoI features at random; T masks the most discriminative positive RoI location. Three classifier/AdamW states use a single frozen backbone and RPN; same negative samples, box regression, scores-to-candidates inference, and no mask at inference. R5 #338 completed 700 effective updates per arm and a shared native H600 export of all 600 frames. The actual first 32 steps were independently reloaded and a new process resumed the shared step from 3,532 to 4,200. This experiment did not enable EMA in any arm; AdamW, RNG, cursor and state were saved. First-32 reserved peak 0.922 GiB; H600 GPU export 87.7 s and 0.920 GiB. Formal CPU appends independently used exact A ×2 for each arm; CPU process 741.09 s, wall 1,213.38 s, peak RSS 2.51 GiB. No extra GPU work or Test1000.

## Formal mAP50–95

| Arm | H600 single (%) | P2E2 (%) | Δ pp | P2E2 new 145 Δ pp | P13E2 (%) | Δ pp | P13E2 new 145 Δ pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| A (27-stream) | — | 60.66397 | — | — | 60.70782 | — | — |
| O | 27.58550 | 60.78060 | +0.11663 | -0.37003 | 60.82501 | +0.11719 | -0.40286 |
| R | 26.73178 | 60.75378 | +0.08981 | -0.31668 | 60.77814 | +0.07032 | -0.50876 |
| T | 26.37507 | 60.75581 | +0.09183 | -0.28386 | 60.76232 | +0.05450 | -0.51812 |

### Causal contrasts

| Comparison | P2E2 Δ pp [paired scene interval] | P13E2 Δ pp [paired scene interval] |
|---|---:|---:|
| T-O | -0.02479 [-0.07543, +0.04747] | -0.06269 [-0.15253, +0.00963] |
| T-R | +0.00203 [-0.05495, +0.04445] | -0.01582 [-0.04802, +0.02371] |
| R-O | -0.02682 [-0.06372, +0.04086] | -0.04687 [-0.14371, +0.01334] |

All 145-new-image increments versus A are negative. T gains +0.1559/+0.0469 pp on bicycle versus O and +0.0891/+0.0511 on seat, but loses boat −0.2114/−0.1124 and tricycle −0.1526/−0.2475. P13E2 additionally loses −0.3935 ball AP. Those are local tradeoffs, not criteria to retune classes or an estimate of online changes.

## Raw classification evidence versus achieved detections

For raw candidates with adequate common same-forward native geometry but no correct prediction in R, T produced 18/11/10 new same-class hits at IoU .50/.75/.90; **0/0/0** of those same identities became new official T-versus-R TP in either pool. Against O the respective raw hits were 12/40/21 and realized **0/3/0** in each pool. This is a result on named comparison cohorts, not the total T gains.

| Contrast | Pool | Final TP gain/loss @ .50 / .75 / .85 / .90 / .95 |
|---|---|---|
| T-O | P2E2 | 2/2 · 10/11 · 12/10 · 8/7 · 3/1 |
| T-O | P13E2 | 2/2 · 9/7 · 8/11 · 7/9 · 3/6 |
| T-R | P2E2 | 0/1 · 3/5 · 6/2 · 3/3 · 0/0 |
| T-R | P13E2 | 0/2 · 3/4 · 7/2 · 2/3 · 0/0 |

For the 629 common .75 localization misses, official recovery O/R/T is 12/13/15 in P2E2 and 13/14/14 in P13E2. Of the 1,808 .90 misses, recovery is 17/18/20 and 10/12/14; the proportion jointly supported by the added stream is only 4/4/4 and 1/2/2 respectively. These counts omit counterpart losses and therefore do not imply improved overall AP; the full gains/losses are preserved.

No evidence that this targeted masking exercise increases effective H600 generalization or reliably transfers new classifications into final detections. Keep models/sources and the fixed dual-pool seal; do not extend or package. A negative conclusion about this exact training intervention does not refute robustness training generally.

**Receipt identity:** formal score SHA-256 `85ec8a157b0c8188e80c1d2a7a16904617302f17951285ff29b15f1a02729205`; sealed blind export receipt `c0b4a3d0f247fd9f2455d1b25c37827849ba03ee0a28ab1a1bbc374db72227a9`; predictions sealed before evaluation `f085b0c50338f41af69e3875e574b27f4617eec9f3dd7fb956f70906a47703bd`. [Aggregate-only reproducibility record](MASK_338_AGGREGATES.json).
