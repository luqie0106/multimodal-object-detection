# WBF P1: nine archived-geometry comparisons finished

**Recommendation: do not promote any of these three historical implementations.** Changing the composition of the pool shifts how much they hurt. It does not uncover a robust gain for any of the three. Official mAP50–95 compared with each pool's sealed own S0, in points:

| Mechanism | True-source REF26 | Mixed25 | Clean1400-25 |
|---|---:|---:|---:|
| R14 geo_no_Y | −0.41949 [−0.56795, −0.29632] | −0.52015 [−0.74644, −0.39671] | −0.10117 [−0.20227, +0.03308] |
| R44 TransferGeometry | −0.54221 [−0.97854, −0.13522] | −0.15626 [−0.56076, +0.13755] | −0.32357 [−0.66335, −0.01512] |
| R44 FamilyMedoid | −0.39720 [−0.73200, +0.10985] | −0.26246 [−0.74278, −0.04577] | +0.01728 [−0.23030, +0.25691] |

Intervals are same-scene paired, 600 draws over 364 groups; not multiplicity-adjusted confirmation. The three pools compare on the **same H600 images**, not three replications. All nine numerically match the official scorer (ten IoU bands, 12 classes). [Full aggregate receipt](wbf_p1_receipts/complete.json) contains absolute AP, the ten thresholds including AP90/95, per-class differences, five folds, shared/novel strata, actual geometry moves, admitted/retained counts, formal matched rescues and losses, and paired cross-pool difference-in-differences.

## What this resolves

- **Remove Y geometry:** harms aggregate AP in both Full-bearing pools, and almost null in Clean. On the matched 25 slots, Clean-minus-Mixed gain shift **+0.41898 pp** [ +0.26458, +0.70183 ]. Same arm's novel scene mAP still −0.09641 pp in Clean. Historical R14 was −0.13919 pp on its own earlier reference (not another cell in this table).
- **TransferGeometry:** formal AP95 rises **+1.05/+1.66/+1.88 pp** while AP75 drops **−0.79/−0.74/−0.84 pp** in REF/Mixed/Clean. This is not a score-reordering explanation: existing score/order/seats were fixed. Same geometry reassignment can change one-to-one TP ownership and earlier-threshold precision. Mixed-minus-REF effect shift **+0.38596 pp** [ +0.14651, +0.53569 ]. Historical R44 under its own pool/anchor was −0.15815 pp.
- **FamilyMedoid:** genuine AP95 rescue but not broad gain. AP95 rises **+2.42/+3.65/+0.83 pp**; formal AP95 GT rescues/losses **148/105, 143/103, 102/55**, respectively. The two Full-bearing pools lose over 1.1 pp AP75. In Clean the small positive macro result had only **2/5** positive folds, **+0.12458** shared and **−0.41326 pp** novel. It is a weak sign flip, not a stable inversion or production selection. Earlier R44 on its own 22-route, different post-processing variant was −0.28395 pp.
- We **cannot** claim Clean estimates online deltas better from these three interventions. There are **0 exact historical production/online pairs for these three operations**, not zero online effects. S0 ends before SAM/Agree/HS; the label exposure, path and maturity changes are confounded. Continue only with a new mechanism or an independently motivated, truly stage-matched online comparison, not parameter repair of these results. Historical STOP and production anchors are unchanged.

## Actual execution and assets

The signed service `mmd-wbf-stage2-p1-20261218a.service` (invocation `24fa117ca76c427f80c7622c740df4f3`) used the existing CPU reservation and shared exclusive replay lock after P0. First32 kept, all 96 checks on the old S0 rows exact, all five historical model predictions reproduced with zero absolute error on the pinned 128-per-fold checks. Budget admission projected 1080.284 core-s; all three mechanisms admitted. Systemd consumed **755.799 CPU core-s** and **756.252 wall s**, peak **905.5 M** as reported by systemd, swap prohibited, GPU 0. Process receipt 755.3236 CPU core-s / 755.6157 wall s. Result directory 24,403,948 bytes. All nine predicted banks were sealed before evaluation labels were opened. No training, detector forward, Test1000, production, parameter sweep or extra historical arm.

- [First-32 admission](wbf_p1_receipts/admission.json) · [Candidate-bank SHA index](wbf_p1_receipts/sealed.json) · [Terminal](wbf_p1_receipts/terminal.json) · [Full metrics and counters](wbf_p1_receipts/complete.json)
- Full metric receipt SHA-256: `e6f88ee1c349a982b3b54f8a3c12bc76044659943923a241bc99b1d563e7342a`. Candidate banks stay in the existing TX `runs/research/wbf-stage2-p1-20261218a/result/`. Only aggregate receipts and frozen code are committed here.
