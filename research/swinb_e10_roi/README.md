# Swin-B E10: native RoI training, frozen visual verification, and conditional M

[Detector B/M §7–8](https://github.com/luqie0106/multimodal-object-detection/blob/5a6b553c7044417ef49a14a8bfcd00b6f189847a/docs/MMD_Astra_round2_detector_20261219.md)
and [fusion B/C](https://github.com/luqie0106/multimodal-object-detection/blob/427da405776f422c1013e39a2acde05d00775566/docs/MMD_fusion_ranking_visual_review_20261219.md).
**Preparation only.** No GPU task, H600 labels, Test1000, production,
queue mutation or TX deployment. Actual E10 is not present on Mac. The TX
previously sealed endpoint is **504,441,400 bytes** with SHA-256
8d6cbb8eecae731b3bd973aaf48d8919d8bc5a0ecdfb3900bc982f9bbc251ebc.
E20 and Aux are not dependencies.

## Training experiment B

- bridge.feature_once makes one frozen native 1024-area RGB E10 pass with
  true Q32 FP32 residual sum, original RPN and native ATSS. R uses at most
  300 true RPN; U uses at most 100 per source and unused RPN fills up to
  the same 300, exact XYXY duplicates counted once. Proposal ordering
  alone sees source scores. Actual resized geometry, not normalized
  original boxes, reaches RoIAlign. No GT proposal-builder arguments.
- heads.Pair clones the real E10 bbox heads **before** precision wrappers
  can introduce a bound-loss closure. Frozen ROI extractor/encoder and
  original heads stay eval/no-grad. Independent optimizers use original
  WD partition, inherited LR 2.5e-5, class/regression output 1e-4,
  batch1/accumulation2, two 700-update epochs, 100 updates warm .10→1
  then flat, gradient clip .10. Same images/augmentation and seeded
  original assigner/sampler, including its training-only GT policy.
- One H600 pass yields original Q32, R(RPN), R(mixed), U(mixed). Native
  single-model decoding and pool Top300 same-native-NMS readout are
  separate; early path requires equal native100 prefix of the pool
  readout and byte-exact original historical Q/Q32/RPN→RoI. The held-out
  pool bridge replaces only B×2, fixes L E6 and all other routes, and uses
  the original paired Q32-slot ledger. Both pool predictions seal before
  opening H600 labels. R-mixed−R-RPN isolates menu; U-mixed−R-mixed
  isolates deployment-matched training. U alone is a potential new detector.
- Runtime is preparation, not armed: no independent TX deployment,
  approved manifest, formal GPU/driver proof, scoring or auto-restart.
  Per-epoch immutable clone+optimizer+RNG+orders leave prior checkpoints
  intact. A separately reviewed official restore path is needed before
  representing arbitrary interrupted B continuation as supported.
- Suggested **80 GPU minutes including ≤12 min admission**, 9 GiB RAM,
  ≤6.8 GiB reserved, 3 GiB disk, zero swap; official score separate
  ≤30 CPU core-min. Historical 600-frame frozen multihead inference
  159.36s implies a 2,800-frame raw feature lower bound of 12.4min;
  new backward, RoI allocation, persistence and export are unmeasured.

## Separate frozen visual RoI B/C

Uses **original E10 head** and exact existing P2E2/P13E2 S0 boxes. No new
geometry/ticket/seat. One shared feature packet serves both pools,
parent class/background/competitor, class-specific decoder, margins,
and symmetric four resized perturbations. Propose ±5% size before any
labels; record clipping/degenerate repetitions. U is per-edge sigma
normalized by original ROI sizes, D is 1−IoU to mean decoded box.
Fewer than 2 legal distinct perturbations is explicitly unsupported.
A single proposed .10 log-odds rule, size/class/score-matched mismatch,
and CROSS readouts are code-only proposals, not presupposed to improve
AP. Report did not specify amplitude: confirm before formal labels.
Suggested 15 GPU/20 CPU and at most +10 GPU/+15 CPU for perturbation in
the **same** feature pass; first32/resource bounds. Report separately.

## Conditional M

Uses exact same already-validated U menu and frozen U RGB logits/regression.
Requires held-out B evidence plus approval and verified immutable per-image
RGB/IR registration/digests, not merely matching dimensions. Missing
input stops; no replacement or dropped comparisons. Shared original
flip/resize-inverted 1.5×64² sampling grid, same robust standardization,
valid mask and padding. Equal-capacity GN/SiLU 16/32/64 twins with a
13-class aux head plus zero-initialized residual on RGB logits. Same
true native fg/bg assignment once, excluding inserted GT-only boxes
from M, equal dual cross-entropies, AdamW 1e-4/WD .01, warm100/clip .10.
Cross-scene permuted IR keeps same proposal IDs; unsupported bins explicit.
Training/placement remains conditional and not armed. Planning maximum
90 GPU/30 CPU, 9 GiB RAM/≤6.8 GiB reserved/3 GiB disk/zero swap.

## Verified

Five Mac fixtures passed (aspect/flip, roster/dedup, exact shared ROI,
paired visible/IR grid+mask and gradient, deterministic matched
counterfactual). [Native CPU receipt](NATIVE_ROI_CPU_SMOKE.json): real
pinned upstream CoStandardRoIHead/RoIAlign/assigner/sampler/loss,
one true optimizer step in **both** clones on synthetic feature maps,
positive/negative samples and nonzero gradients, native and pool-cap
prefix checks, shared dual-list visual/perturb reads. Wall 4.01 seconds.
This was not an E10-weight or GPU admission, had no dataset samples or
AP. No large checkpoint was copied from TX.

**Latest cold review revision:** [ADMISSION_REVIEW.md](ADMISSION_REVIEW.md)
has the exact pre-training historical identity gate, frozen E05 score-only
bridge and conditional B→M certificate. The 55d45ba planning snapshot and
CPU fixture are not a formal readiness receipt.
