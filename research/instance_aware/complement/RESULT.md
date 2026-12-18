# 1280 × B2 strict reserve: positive H371 point value, below the +0.5 pp target

**The fixed combination gained +0.25041 pp against its exact P13E2 baseline, and only +0.09373 pp over the stronger single arm.** Neither frozen practical screen (+0.50 pp vs REF, plus +0.15 over best single) is met. No production, new fitting, or secondary recipe. No evidence of positive interaction: the observed effect is close to additive **within this same experiment**, not a license to add unrelated historical APs.

## Official P13E2 S0 results

Matched retrospective **371 images / 259 scenes / 2,534 GT**, original WBF/RealCredit/Top100 and 600 scene-paired draws. H371 is a subset already used for B2, not all H600. The historical Dense-scene-novel H145 values are descriptive and not independent.

| Frozen arm | mAP50–95 | Δ pp vs REF (95% paired interval) | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|---:|
| REF | 59.96716 | 0 | 82.31271 | 64.89460 | 31.62100 | 13.73466 |
| A: 1280 replacing XFinal ×4 | 60.12384 | +0.15668 [−0.23544,+0.56513] | 82.47273 | 65.59473 | 31.72101 | 13.86394 |
| B: B2 strict reserve extras ×2 | 60.06712 | +0.09996 [−0.06804,+0.23237] | 82.33307 | 65.03633 | 31.72000 | 13.98427 |
| AB: both | **60.21757** | **+0.25041 [−0.24632,+0.71107]** | 82.56848 | 65.56288 | 31.86269 | 14.12399 |

- AB−A **+0.09373** [−0.11591,+0.21024]; AB−B **+0.15045** [−0.25176,+0.52984]. Practical D uses the stronger single or REF **within each draw**: **+0.09373 [−0.29210,+0.20823]**. Interaction I **−0.00623 [−0.14967,+0.09423]**.
- AB was positive vs REF in 4/5 folds, but gains were not uniformly large. Excluding ball/tricycle as a fixed diagnostic, mAP10 gained **+0.27584 pp**; main positive class contributions were bicycle, garbage can and seat, not a single rare class. On H145, A **−0.12664**, B **+0.06779**, AB **+0.07726** vs its 53.52284% REF; AB beat B there by only **+0.00948**. That subset is not an arms selector.
- No equivalence claim for the online score. This is a mature S0 evaluation, without SAM, Agree20 or HS. The earlier 1280-only online 61.3 did not determine this joint experiment and does not prove other high-resolution geometry is worthless.

## Did genuinely different detections survive?

The exact old B2 NATIVE array replicated its paired archived Dense native bank. GUIDANCE emitted 32,799 genuinely unchanged old rows and **4,301 unique new same-class/exact-coordinate keys**, with no same-coordinate score-only changes counted as new. A different set of 4,301 missing old user rows was counted as displacement and **not added**. Every image had at least one eligible extra. The old score scale and extra-slot ×2 weight were held; no native Dense parent was re-added. Identity is exact archived output row ordinal/class/coordinates/confidence, **not** unarchived decoder query lineage.

| Final exact GT matching vs REF | A gains / losses | B gains / losses | AB gains / losses |
|---|---:|---:|---:|
| IoU .50 | 8 / 4 | 1 / 1 | 10 / 4 |
| IoU .75 | 23 / 16 | 2 / 2 | 22 / 18 |
| IoU .90 | 31 / 27 | 1 / 0 | 31 / 25 |
| IoU .95 | 20 / 11 | 1 / 1 | 21 / 11 |

At .90/.95 the 1280 detector alone had 206/114 raw reachable GT beyond its replaced XFinal slot, not beyond the full strong pool. The B2 extra raw rows reached 26/13 GT; **only 1/2** were beyond both the old XFinal and 1280 reachable sets at those thresholds. The joint retained **31/19** strict GT gains attributable to A rather than B. It did not retain the sole .90 B-only gain; there was no .95 B-only gain, and AB realized **one** .95 success missed by both singles. The observed transfer is **weak complement plus ranking/competition**, not strong recovery of separate missed objects. The experiment does not isolate score calibration from candidate-set changes, and neither raw count nor AP interaction proves a causal ranking effect.

## Receipt and next decision

REF exact 371/371 across every row; all candidate arrays sealed before consulting labels. Service exit 0, CPU **235.04 core-s** (3.92 core-min), wall **235.98 s**, peak **2,361,704 KiB** (~2.25 GiB), **zero GPU**. Original 61.7 asset, main and FIFO unchanged. Closed this recipe; no repeat, thresholds or production. The strongest separate design for a next approval is **GD-T12 as a geometry-only new proposal with no extra vote**; its native-only evidence is not a demonstrated joint gain. [Recent mechanism review and ranked options](REVIEW.md).

[Fixed protocol](PROTOCOL.md) · [All scores, intervals and match counts](RESULT.json) · [Resources and sealed cache identities](RESOURCES.txt)
