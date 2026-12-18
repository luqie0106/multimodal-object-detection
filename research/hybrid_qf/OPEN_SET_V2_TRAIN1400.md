# V2 Train1400: formal stage T handoff

[Authorized fixed protocol 4b96618](https://github.com/luqie0106/multimodal-object-detection/blob/4b9661832a3a7ab127f1ee8f36c18a6ec0616a2d/research/hybrid_qf/der_train1400/FORMAL_BUDGET.md).
[CPU-verified Pre300 architecture](OPEN_SET_V2.md) is unchanged.
**T requires independently complete A700, B700 (#122 plus B243/E archives),
and mature H600 input receipts; it never blocks the existing queue while
waiting for any of them.** V1 remains separate and is not a T acceptance
criterion. Same-A-only H600 is not part of this approved path.

## Training and boundaries

- Same frozen A-only D_A, E_A (FP32) and R_A endpoints for A/B. Main A4→B8,
  control B4→B8; both 8,400 images / 2,100 effective updates, same initial
  seed and final eight B traversal orders. Four-image accumulation, AdamW
  3e−4/WD 1e−4/clip 1, BF16 head and FP32 objective, no best epoch.
  In-sample A supervision is not folded validation; the comparison tests
  replacing four B passes under equal resources. No extra formal model fits.
- The first 40 actual steps count. All required trainable paths must register
  real gradients. Initial startup/archive uses actual accrued time. Use the
  slower of steps 9–40 P75 or median×1.25, and a pinned real H feature-only
  timing subset (no labels or output files) for the remaining 3,600 image
  passes, plus final overhead. Any forecast or hard budget failure stops,
  no data reduction or threshold edits. Both weights and identities seal
  before formal H inference; CPU scoring reads H annotations only afterward.
- T cumulative budget: GPU lock 45 min; CPU 65 core-min; service 75 min;
  RAM 7 GiB, CUDA reserved 5 GiB, disk 0.9 GiB, no swap. The same independent
  user systemd service will do label-free REF replay, training then H
  predictions under a single exclusive GPU budget, release GPU, then run the
  unified CPU scorer. A/H export phases own their **separate** approved
  caps. No Test1000, no competition production or submission, no changes to
  old artifacts, trained parents, main or other queue jobs.

## Mature H600 P2E2/P13E2 only; explicitly S0

Use actual mature XFinal (D), IRX Train1400 Real (E), and RF-native final (R).
D/R native geometry only from the exact original precision and member
identity; E native state derives from the same new FP32 Real RGB/IR forward
of the original IRX EMA, never from an approximate lookup in old BF16 rows.
`replay_open_set_v2_mature.py` uses the pinned existing replay core at
59890746… and verifies each historical BF16 reference row for all 600 images.
The other 22 streams, original D/R, source weights, C4/Best additions,
R6/R7 witness, actual per-fold 32-column RealCredit, WBF75, NMS90 and Top100
are unchanged in the same-endpoint REF* replay except for E's FP32 endpoint.
Each pool's REF* is an ordinary, replaceable input, not a four-stream vote.
The separate historical BF16 references remain read-only counterfactuals.
The original 61.7 RealHS product is only an unchanged inactive fallback;
there is no active RealHS adapter or re-scored competition package here.

**V2 replaces the terminal S0 detection set decision.** Scores for its new
geometry come from its own class and ordinal localization estimate: no
unknown RealCredit witness is synthesized or guessed for a new geometry, no
credit is multiplied twice, no old NMS is applied after the V2 set, and no
SAM/Agree20/HS runs. Therefore compare two outputs at the same S0 stage, not
a claim that active V2 implements the full historical RealHS contract.

Outputs: H600, scene-disjoint H145, and other H455; each pool's original
reference, same-endpoint REF*, both frozen real models and **only inference**
permutation of A→B (same image/family/class/native score band). The latter is
a sensitivity check, not a same-training-dose proof of visual causality.
Also save mature native standalone AP, actual original/new/REF occupancy,
learned/exact/same-query duplicate counts, and formal .75/.90/.95 rescue and
damage with rescued-parent pre-V2 NMS/Top100 gates. Compare official
mAP50–95; H600 images are held out from A+B but not all its scenes or every
upstream fixed mature-base constituent are necessarily independent. No H
adaptation, subgroup selection or automatic promotion.

## Native queue, signed input and runtime receipt

- Existing native queue hands off only after admission. The source stage
  requires all three complete receipts and seals archive identities into
  `run_plan.json`. `prepare_open_set_v2_t.py` writes/validates source and plan
  bindings in `spec.json`, **does not enqueue**. Paths must be explicitly
  named from each admitted manifest. No runtime search for “latest”.
- Producer manifest A/H: `mmd-v2-same-forward-native-bank-v1`,
  `sources.{D,E,R}` provides filename/SHA, checkpoint, exact view, precision,
  candidate/hidden dtype, and explicit same-forward geometry path/SHA.
  Its adjacent COMPLETE service receipt binds the manifest SHA. Mature D/R
  require exact historical geometry across all images; mature E's FP32
  geometry SHA is the one used by both the E bank and REF* replay. PT banks
  are keyed by verified stem with `rows` FP64/N×6, `query_id` int64 and
  `native_feature` N×256. B700 E alone uses the signed R25 NPZ with no
  recomputation of stored geometry. B457 requires both normal certified
  exports from the existing job, and will not be repeated.
- Under queue claim the dispatcher starts a single low-priority, no-restart
  service, no substitute scheduler. It performs exact mature CPU replay
  with the existing replay guard and physical-core placement, obtains the
  project GPU lock only for two train arms plus five mature outputs, and
  scores after dropping the lock. Persist each real phase exit and cumulative
  resources; STOP does not rerun or block unrelated independent approvals.
  Source, assets and logs are separate and never overwrite prior files.

No repeat synthetic tests or paper/asset audit have been run for this
adapter. Python static checks are not asset admission or a stage-T launch.
