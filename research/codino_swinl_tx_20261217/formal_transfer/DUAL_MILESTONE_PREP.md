# e10/e20/e24 one-forward dual native/raw stage

**CPU preparation only.** No H600 run, GPU validation, new FIFO item,
production work, or edit to the deployed #145/#147 implementation. The
new `export_milestone_dual.py` will not initialize CUDA without a separate
owner-approved exact release, verified training milestone and shared
GPU lock. Neither the continuation dispatch nor scoring is started.

## Positional decode and bank contract

The pinned MMDetection model is Co-DINO with the original final-layer
900-query by twelve-class sigmoid logits. The exporter calls native
`model(..., mode="predict")` once per image. It temporarily observes
the pinned **actual** head method: at its original Soft-NMS ingress,
save the exact 300 candidates and actual native topk indices; at its
egress, save original keep indices, rows and adjusted scores. These
read-only taps use the same final-layer positional decoder, original
input resize, pixel XYXY mapping to original dimensions and stable
native row identity, including score ties. No extra forward, no
second decode, no repeated topk, no WBF, no score rescaling. The
original Soft-NMS (.8) and original bridge remain unchanged.

Outputs are:
- `raw-top300.jsonl`: exactly 300 **pre-Soft-NMS** rows per image, already
  in source pixel XYXY, with exact original sigmoid scores and zero-based
  12-class ID. Query/class identities are `flat_id // 12` and
  `flat_id % 12`, in native order. Distinct classes may reference the
  same query, just as in the official detector.
- `native-top100.jsonl`: first <=100 rows **after native Soft-NMS**,
  exact native adjusted scores, boxes and classes. Each row's original
  `raw_rank` and flattened/query identities match the input.
- `dual-bank-export.json`: only after both files are materialized,
  authoritatively pinned by milestone/parent and H600 image list, hashes,
  class order and 600 exact forwards. Partial/unsealed pairs are refused.

The CPU candidate checker `preflight_dual_banks.py` verifies both
hashes, unique image identity and dimension order, row links and
category schema before truth labels become accessible. Existing
`score.py --milestone 10|20|24` consumes native Top100 for standalone
AP and pre-Soft-NMS Top300 for the immutable mature C3 comparison's
own fixed ingress and unchanged downstream scorer. Checkpoint/epoch
are matched to the independently successful segment. Raw is not
mistaken for a native postprocess score arm; all AP50/75/90/95 and
mAP50–95/complete per-class results use the canonical scorer. The
old `score.py <run>` path with no flag still accepts only the old
#145 output schema.

**e6**: its existing locked native bank already contains post-Soft-NMS
rows. If sealed, use its first 100 without ever running e6 again.
No old pre-Soft-NMS bank or query lineage was recorded. Report this as
unavailable, not guessed. The earlier e6 mature result consumed its
post-Soft-NMS source and must be labelled separately from the
prospective raw-input mature e10/e20/e24 series. Native AP is directly
comparable as long as it is the exact old frozen H600 evaluator.

## Verified and still pending

- TX CPU fixtures called the **actual** upstream `CoDINOHead` native
  topk, positional conversion and Soft-NMS routines using the exact
  pinned source. Two synthetic native-resolution cases passed:
  FP32 to 1920×1080, BF16 to 640×360. They covered respectively
  188 and 297 score ties, overlapping geometry and nontrivial
  Soft-NMS order, exactly 1 head forward and 300/100 records. New
  native boxes/scores/labels were exactly equal to uninstrumented
  output; query/class mapping and row keep indices passed. Original
  Soft-NMS emitted its known NumPy division warning on degenerate
  synthetic overlap, while exact original native result and finite
  row evidence still passed. No change to the operator.
- CPU bank verifier fixture accepted a correct link map and rejected
  reversed rank mapping, invalid labels and frame mismatch. No H600
  or Test1000 content was consumed by these tests. These are not runs
  of the full detector on H600.
- Explicit `continue_entry.py inspect-resume` offers a CUDA-masked,
  SHA-pinned same-FD mmap acceptance path. It checks old e6 or real
  prior milestone state, optimizer and RNG schema, exact absolute
  counters, expected next epoch and next LR without restoring a
  live model or launching training. The separately operating low-cost
  watcher remains the preferred one-time check of the real e6.
- Future formal sentinel, new GPU restore proof, current phase
  scheduling/resource admission, whole-detector dual capture on SM120,
  native/mature H600 scores, and raw coverage remain unverified.
