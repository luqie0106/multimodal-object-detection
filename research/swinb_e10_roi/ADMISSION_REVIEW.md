# Cold admission revision: B / M / frozen visual B-C

This revision addresses the first independent review of `55d45ba`.
**Not deployed, no formal compute and no admission claimed.** No GPU,
queue, production, H600 truth or Test1000 access. The original E10,
WBF/RealCredit and the currently scheduled work are unchanged.

| Scope | What was concretely fixed | What still blocks a formal attempt |
|---|---|---|
| B paired head training | `entry.run_checked` cannot construct the optimizer/update either arm until its formal first32 H600 **image-only** witnesses complete. Old Q, Q32, resized shapes, full RPN, RPN→RoI and old raw300 query-class/score/geometry/order must match exactly (no tolerance), including original raw300 release and both archived precision score identities. Q32 pool reuses the original 300 rows per image, not a new top-k. The same old normalization is applied in FP64; native standalone uses old fixed E05, not the mature cutoff. One immutable U-only FP32 head is independently reopened, then the R/U fit seal binds it and the 600-image heldout panel. All 600 Q32 ingress identities must also pass before scoring. | Owners must freeze the independent 600-frame history hash manifest and the old Q32 gzip from authorized existing assets. The latest source and actual focused TX release wrapper/lease need independent staff verification. Only newly approved formal startup can run actual 32 real E10 forward/readbacks. If those are unequal: **STOP before updates**, no relax/reorder. The 32 proof frames are charged; trained heads need a separate 600 heldout forward because pre-training activations are never retained. |
| Conditional M | `m_certificate.BCertificate` derives actual field-bound identities from B's independent U-only tensors, native GPU release, fixed heldout candidate seal, and two official pools + native scoreboard (no fake `held_out_success` boolean). Requires a separately reviewed actual matched opportunity, or an already sealed real background/confusion audit; this is no automatic promotion. Exact load and tensor equality authenticate frozen U. `RegisteredPairs` binds a separately authenticated per-image alignment audit and body to image file hashes, calibration evidence, exact pixel affine and geometry (not equal dims or a flag). Top100 and native-NMS pool300 readouts share `decode_logits` with B, and raw grayscale planes are moved to the actual proposal device only in a future scoped run. | B has not run, independent IR registration proof has not been established, no M certificate or new M permit exists. No M runner can start based on this file; no use of an unverified same-size pair. |
| Frozen RoI B/C visual | Real frozen P2E2/P13E2 S0, immutable original rows and SHA, zero refits/regenerated WBF, same exact feature extraction. Candidate panels seal before labels. `visual_replay` uses exact [previously checked E4 E05 assessor source](https://github.com/luqie0106/multimodal-object-detection/tree/aef72086863b82e36d0fb93ab915f71d7c2793ab/research/e4_independent_set), not approximate scoring. Both original mAP replay anchors, 364-scene/600 paired replicates, five folds, 145/455, duplicates, match gains/losses, AP cells, and CROSS equality of original matches are fixed. Within equal class/size/base-score bins U-PERM is constrained to the same stability support; unswappable bins stay put, and actual shuffle coverage is recorded. The one report's CROSS on the declared C+D+U is a readout of the same scores, not another policy. | Exact existing backend fingerprint source is identified; this new bridge has not formally scored. Owner must approve the single .10 log-odds and ±5% perturbation as proposed, two mature REF identities, and genuine native outer completion/cgroup release before the independent CPU sidecar. No procedure chooses a better dose, arm or pool after H600. |

The B/Q32 standalone archival check is `48.74432509345072%`, with all
ten AP cells from the original preserved Q32 score; P2E2/P13E2 old
Q32-slot score NPZs remain distinct from the visual B/C plain mature
baseline (60.3764695286062% and 60.46407914011248%). A borrow of one parent
as the other is a stop. Original H600 counts are 600 images and 4,028 GT.
The code verifies genuine FIFO task/PID-run-token/lease identity at future
GPU startup and refuses CPU scoring if no actual sealed GPU terminal or
if another native work fence is present. It does **not** create a
launcher, permit, queue entry or readiness seal for any phase.

## Actual low-load local verification (not E10)

- 10/10 CPU fixture tests passed on Mac. Five additional regressions
  exercise the **real** B entry transition with a witnessed injected
  failure, exact row/ordering/score/coordinate negative checks,
  existing 12-class score semantics, same-support permutation, real
  PyTorch U weight serialization and strict readback on *fixture* tensors,
  and refusal of a claimed boolean heldout/calibration record.
- Actual pinned native `CoStandardRoIHead` CPU fixture rerun: R/U each
  performed one real effective AdamW update backed by real upstream
  assignment/sampling and FP32 RoI loss. Native 48 / mixed 60 rows
  (does not exercise the Top300 cap), gradient norms 265.9925 / 201.3151,
  9 RoIAlign dispatches, 5 NMS dispatches, 3.104 s wall inside script.
  No real E10 checkpoint or pixels loaded.
- The independent signature should reference this revision and the proposed
  truthful release, not the fixture's fake successor receipts. No TX
  assessment/GPU clock measurement was made.

Budget proposals stay distinct: B ≤80 GPU min (first admission ≤12 min,
including egress and compared projections) plus ≤30 CPU core-min
for independent scoring; M ≤90 GPU min only if separately eligible;
frozen B and C share one extraction for ≤25 GPU min total and ≤35
CPU core-min. B/M proposed 9 GiB host / 6.8 GiB reserved / zero swap;
frozen visual proposed 8 GiB host / 6.8 GiB reserved / zero swap.
Need fresh owner approval, guarded schedule and real resource readback
before all formal work.
