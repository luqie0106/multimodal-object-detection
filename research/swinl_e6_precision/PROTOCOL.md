# Swin-L E6, one shared H600 precision and head export

Authorization: Sentinel_68a8abaf45d8819194132409feba0b5f. This is a
frozen model evaluation, not a training run or production experiment. No
Test1000 access, no L/B continuation, and no B precision re-export. The
antecedent research folder is kept intact. It has 600 already-completed B
GPU captures (plus a first-image debug copy) and only eight L CPU captures.
The older L native-only 600-image export is preserved as an exact witness.

## Capture and scientific contrasts

- Use the exact verified #145 E6 endpoint, original frozen Swin-L parent,
  CUDA SM120 fused MSDA, original 1024²-area BGR→original preprocessing,
  no augmented views, no BF16 weights mutation. The fixed H600 source is
  an **image-only original manifest**, with labels inaccessible to the
  GPU entry.
- Execute exactly one shared `extract_feat`, one query encoder/decoder
  per image. Old native comparison must match all original ordered
  source-pixel xyxy, scores, classes and image identities. Do not swap in a
  newly sampled native baseline on mismatch. Preserve partial outputs and
  stop instead.
- Native determines the one actual BF16 sigmoid / flattened Top300 query
  identity. Adjusted arms reuse the exact raw scores, classes, query IDs
  and tie ordering prior to Soft-NMS; post-NMS scores and retained rows may
  differ. The fixed original method is compiled from the hash-checked
  legacy method with only taps and raw TopK replay; no old file is edited.
- OFFSET promotes already inverse-scaled original xyxy to FP32 only at
  the existing Soft-NMS boundary. FULL uses the actual outer-head BF16
  residual promoted to FP32 before adding the original FP32 reference's
  inverse sigmoid (eps 1e-3), keeps FP32 through sigmoid, conversion,
  rounding and Soft-NMS, and never substitutes the decoder's next reference.
- ATSS and RoI both use the same actual encoder map tensors converted to
  FP32. RPN intermediate proposals remain in network-pixel coordinates
  and are retained with image/geometry identity as a diagnosis bank, not
  submitted as ordinary detections. RoI uses native proposal routing,
  rescale=True. No new threshold, head, credit, vote or model.
- Save five distinct source-space banks and categorical raw/kept query
  IDs with 600 exact rows in an independently SHA-bound atomically sealed
  gzip. First32 is accounted and retained. Original 16–32 throughput
  extrapolation plus safety margin must fit the remaining real lock time;
  otherwise stop without another run.

## Scoring, distinct from inference

Once native original release and immutable bank are both proved, separate
CUDA-hidden scoring. Report official standalone E05 mAP50–95 plus class and
IoU results from the five native outputs. For mature P2E2/P13E2, keep the
same 25 IRX S0 streams and C3, original B E10 ×2, old WBF and RealCredit,
fixed NMS70/0.001 L ingress. The old native L ×2+B ×2 matched ledger is
reused only after exact new native output and per-image ingress roundtrip.
Four new variants each replace only the L ×2 slot in each reference
configuration. Independent heads are not bundled, searched or tuned.
Paired intervals and five-fold summaries use the original scorer; no new
data or parameters. Seal every 30 images and arm result separately.
The resulting AP is mature S0 before SAM, not the final RealHS/Test1000
or leaderboard. No implicit advancement or production.

## Read-only gates, finite resources

GPU locked-time 480 s cumulative including startup and prefix, 5 GiB
reserved/allocator cap, 8 GiB RAM, no swap, true original GPU FIFO and
independent systemd. Explicit following no-GPU manual barrier protects
historical queued L/B and unrelated jobs. CPU scoring uses the original
shared guarded replay lock/core6, 25 core-min, 35 min service wall, 5 GiB
RAM/0 swap, with original runtime PSI protections. Shared output ceiling
768 MiB. CPU candidates estimated 10–18 useful core-min based on earlier
480 s for 4 mature scoring arms, with guarded first30 uptake. The CPU tail
cannot consume GPU time and may wait for an actual safe CPU reservation;
a repaired scoring stage may only use sealed candidates, no reinference.

## One exact import recovery (owner bc959b84)

Original #189 created a real isolated service but exited at a vendored
import before CUDA initialization and before any image. The original
model startup calls freeze.build → fit.deps, which installs the pinned
project path; the new first reviewed entry had imported vendored names
before that. #189's private terminal and log are pinned verbatim. Its
12.211689546755679 lock seconds are charged against the original 480:
remaining at most 467.7883104532443 seconds, including all startup and
confirmation. #190 preserved manual hold with real GPU release. This
version aligns dependency sequencing with the original CLI, with a true
CUDA-hidden prior check executing the same runtime and real lazy
vendored imports after fit.deps (no model run). No experiment/math
changes; fresh #191 with #192 safeguard only, only on the owner-approved
one-time resume. A subsequent engineering failure is terminal and does
not trigger another attempt.
