# Full H600: 1280 × strict B2 reserve adds a little beyond 1280, not a strong joint recovery

The owner-approved **single frozen 2×2 comparison** finished. Every one of the **600+600 exact REF** image predictions matched its historical mature S0 anchor before scoring. Recomputed A and REF AP matrices, per-class ledgers, winner IDs and output lengths also matched the independently archived historical arrays byte-equivalently in value. This is **the same 600 H600 images / 364 scenes / 4,028 GT** for both pools, not two independent test sets. The H371 experiment is a previously inspected subset, not confirmation; the 229 genuine additional B2 exports do not add any Dense scene-novel images (the old H145 itself was not rescored here).

| Pool | Arm | mAP50–95 % | AP50 | AP75 | AP90 | AP95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| P2E2 | REF | 60.37647 | 85.17479 | 65.50160 | 28.81901 | 9.83327 |
| P2E2 | A: 1280 XFinal ×4 | 60.61163 | 85.32950 | 66.64233 | 29.28650 | 9.56651 |
| P2E2 | B: strict B2 novelty ×2 | 60.43131 | 85.29573 | 65.50675 | 28.78363 | 9.83619 |
| P2E2 | AB | **60.71277** | 85.45476 | 66.78153 | 29.22113 | 9.44637 |
| P13E2 | REF | 60.46408 | 85.17716 | 66.15723 | 28.54931 | 9.87161 |
| P13E2 | A: 1280 XFinal ×4 | 60.63256 | 85.21781 | 67.29240 | 28.97642 | 9.86968 |
| P13E2 | B: strict B2 novelty ×2 | 60.51867 | 85.21300 | 66.23132 | 28.56484 | 10.00131 |
| P13E2 | AB | **60.65236** | 85.28038 | 67.23242 | 28.97760 | 9.98495 |

| Contrast | P2E2 Δpp [paired 95%] | P13E2 Δpp [paired 95%] |
| --- | --- | --- |
| A−REF | +0.23516 [−0.26899,+0.67122] | +0.16848 [−0.19892,+0.47800] |
| B−REF | +0.05484 [−0.09609,+0.12787] | +0.05459 [−0.02495,+0.15114] |
| AB−REF | **+0.33630** [−0.22333,+0.76671] | **+0.18828** [−0.20269,+0.53580] |
| AB−A | +0.10114 [−0.05859,+0.23271] | +0.01980 [−0.08972,+0.14743] |
| AB−B | +0.28146 [−0.18161,+0.69011] | +0.13368 [−0.24107,+0.44379] |
| D = AB−best per paired draw | +0.10114 [−0.22333,+0.21131] | +0.01980 [−0.24107,+0.14644] |
| I = AB−A−B+REF | +0.04630 [−0.09605,+0.21996] | −0.03479 [−0.13732,+0.05462] |

D permits REF as a choice and uses the strongest single within each draw. AB−A was positive in 4/5 P2 and 3/5 P13 folds. In P2, ball alone accounts for about +0.08368 pp of the +0.10114 AB−A point via class macro averaging; excluding the fixed ball/tricycle classes as a descriptive mAP10 diagnostic gives AB−A +0.01671/+0.03840 pp. These are diagnostics, not post-hoc gates or a reason to tune classes.

**What actually survived.** B2 GUIDANCE kept 53,291 original rows exactly and emitted 6,709 genuine distinct same-class novel coordinates in 598/600 images; 6,709 absent old native rows were **not** inserted or removed from the main pool. On the two images with no novel action B/AB exactly defaulted to REF/A. Relative to REF, AB’s official IoU .90/.95 one-to-one gain/loss was **61/44 and 29/33** in P2, **51/50 and 29/24** in P13. All A-only additions were retained in the joint arms (60/28 and 51/27). Neither pool retained the isolated B-only .90 gain(s) (1 in P2, 2 in P13); both had exactly one AB .95 hit neither A nor B delivered. P2 AP95 was −0.387 pp against REF and −0.120 against A, while P13 AP95 was +0.113 against REF and +0.115 against A. That contrast is why strict hits are not sufficient to explain AP or forecast production.

**Decision:** preserve the configuration and evidence, but do not rank it as a standalone production priority right now. On the more production-like P13 proxy, the incremental B2 contribution is +0.020 pp, not a demonstrated unlock; overall findings support a positive point on both views, primarily driven by 1280. There is no consistent positive interaction, and neither the previously negative 1280-only online 61.3% nor the S0 joint result predicts the whole RealHS chain with unverified Test1000 B2 input. This decision is not based on a fixed +0.5 threshold, a single IoU metric, or a confidence interval veto. Preserve the incumbent 61.7% and historic evidence; no automatic production, rerun, new GPU, or threshold search.

Execution: TX service `mmd-complement-1280-b2-h600-20261218a.service`, invocation `86316868256f4817978b5c5834d03277`, **16:10:51–16:24:46 Beijing time**, success exit 0. **634.513 CPU-core seconds (10.575 core-min), 834.986 wall seconds (13.916 min), peak RSS 2,383,896 KiB (2.273 GiB), zero swap/GPU**, and 24,968,216 bytes added on TX. Existing guard, one physical core6, idle I/O, no FIFO change; Swin-L remained active. No model new forward, training/fitting, SAM, Agree20, HS, Test1000 or production package. This service released its replay handle at exit; availability to other jobs is separately governed by the existing lock.

- [Frozen plan and controls](PLAN.md), source commit `ae237ea1c3763e4ed1a7083bfb80bce21ee1a60c`.
- [Aggregate formal result](result.json), SHA256 `f0d26d11bf12080e07645e6909a073e05944a6e05cdf50bc6a5774c0ca303223`; every threshold/class and original folds.
- [Systemd resource receipt](RESOURCES.txt). Sealed predictions and row-level/labeled match ledgers stay on TX.
