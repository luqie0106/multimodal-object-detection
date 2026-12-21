# P0 E1: paired corners as independent Mask E5 proposals
Protocol 63edb6858ca912c3e5e60a381b3b3d49f3bc3067, section 3. Authorized scope: 700 effective steps only, R5 #314; 2100-step planned scheduler truncated at 700, with no continuation; no Test1000, no alteration to #250, no extra GPU experiment.

- Actual Fusion CPU real batch2 and full checkpoint independent reload; native frozen Mask V2 E5 reader and the shared-forward F path produced exactly the same rows on the two test inputs (300, 205), 256 native RPN proposals each.
- Actual GPU first 32 completed and verified; updates 32/33 preserved full AdamW state, cursor, RNG, planned 6.4e-5 → 6.6e-5 linear warmup. Both new branches received finite gradients and changed parameters. First segment elapsed 9.81 s, torch peak 736 MiB reserved / 651.42 MiB allocated. These are stage measurements, not an end-to-end estimate.
- F = native RPN; D = fixed TL extrapolation; P = same TL list, compatible BR when available, else same fallback. D/P replace the same number of native RPN tail slots and preserve the original Mask class score, regression, NMS and Top300. RPN scores and proposal budgets are explicitly validated. The exact same weighted fixed readout is supplied to the evaluator for each arm.
- Distinguish preclassification geometry coverage from native detector predictions and actual final TP. P may beat D without beating F, or show proposal gains without retaining mature-pool AP; neither alone warrants continuation.

**Decision:** close the current dual-corner readout at 700 updates. Keep the original Mask E5 and sealed research assets; do not continue to 2,100 or produce Test1000. This does not rule out a materially different proposal mechanism or training contract.

## GPU and independent archive validation
R5 #314 reached `done` with `release_proof.safe=true`. Update 700: `38a8c09ff79c22c4e749255d8c6bb4182d46b282211a9d312b9f3f29c7ae45d2`. 600-image export receipt: `3ce4ec16baa1bf11489e664404f3ef4fd16573c57cae8896c4c12548be298b0d`. Three GPU stage wall times 9.81/98.30/77.59s (185.70s total; 91.24s model update-loop time); peak reserved 940 MiB, allocated 770.39 MiB. No further update was launched.
- F matched the independently archived original E5 native candidates **600/600 images, all 81,117 rows**. D and P each preserved all 153,600 proposal seats across H600, replacing the same 36,848 tail slots. P was different from D in 448 proposals (1.216% of eligible slots; 260 images); the difference survived ROI/native NMS in 169 images. There were 19 BR reuses. These are label-blind reach metrics, not TP.
- Eight fixed Train1400 diagnostic images at step 700: TL/BR positive-grid counts 65/65; actual local maxima 6/10; Top128 hit counts 1/4. Valid extrapolation 450, BR pairing 3 (0.67%). Evidence of learning a useful fully independent paired mechanism was weak at 700.
- Two CPU scoring admission issues were real and isolated: extraneous Python cache in an archived shared dependency view, then the historical mature evaluator's fixed CPU6 affinity requirement. Recovered by recreating an exact allowlisted read-only view without modifying the archive, and using the same Fusion executable bound to CPU6. Original R5, F/D/P candidates, cache ancestry, and scoring rules were untouched; no additional GPU activity.

## Formal independent H600 findings
All numbers below are overall mAP50–95 (%); changes are percentage points. A is the exact sealed mature-pool parent, and each F/D/P arm adds one source at ×2; nothing is combined. Official baseline, stem, source-order, cache hash and winner-index parity passed.

| Readout | H600 single | P2E2 | Δ vs A | P13E2 | Δ vs A |
|---|---:|---:|---:|---:|---:|
| A (no Mask) | — | 60.663975 | — | 60.707822 | — |
| F frozen native RPN | 27.557766 | 60.757588 | +0.093613 | 60.824128 | +0.116306 |
| D TL-only, same seat budget | 26.956732 | 60.785486 | +0.121512 | 60.820923 | +0.113101 |
| P TL + compatible BR | 26.959512 | 60.785623 | +0.121649 | 60.820983 | +0.113161 |

- **Causal geometry comparison P−D:** P2E2 +0.000137 pp, P13E2 +0.000060 pp, with zero final gained and lost TP at **all ten IoU thresholds** in both pools. The only gained native proposal coverage was one target at IoU .55 in one scene, with no increase at .50, .75, .85, .90 or .95. The one .55 case was in a shared scene; the 145 novel-scene images had zero additional P−D proposal coverage at every threshold. No multi-scene strict-IoU signal. The two paired intervals cross zero; that is risk context, not the reason for stopping.
- **Practical frozen comparison P−F:** +0.028035/−0.003144 pp in P2E2/P13E2. Native proposal coverage changes (gained/lost targets) at .50/.75/.85/.90/.95 are 2/57, 0/41, 1/12, 1/4, and 0/1. At final fusion the corresponding G/L are P2E2 0/1, 1/3, 1/2, 4/1, 2/0; P13E2 0/1, 1/1, 1/2, 2/2, 1/1. Final gains can reflect changed competition; they are not automatically attributable to new native proposal geometry. The exact P−D measure shows they are not evidence for the added BR pairing mechanism.
- At IoU .90, D/P each supply 17 native same-class targets inaccessible to any cached-parent geometry (F: 14); none converted into a final gained TP in either pool. At IoU .75 the analogous native count and final conversion are one for all F/D/P in both pools. The fact that both D/P beat the no-Mask parent is evidence about the frozen Mask source, not a causal effect of corner pairing. D slightly beats F on one pool while falling slightly in the other; this run does not justify a separate production variant or dose extension.

Formal CPU score seal SHA-256 `b18f92d5024af88bd2dfc0eac91a239f718b562960b33abc3647558c60dea4b9`, held-out blind replay sealed before GT. CPU assessment took 728.14 s wall / 727.93 s CPU (12.13 core-min), about 2.50 GiB peak RSS. All aggregate statistics, including per-class changes by pool, distinct-scene counts and the 145 novel-scene-image stratum, are in `P0_E1_AGGREGATES.json` (no candidate rows, images, or GT instances). R5 released normally; no queue/mother/production edits were made by this worker.
