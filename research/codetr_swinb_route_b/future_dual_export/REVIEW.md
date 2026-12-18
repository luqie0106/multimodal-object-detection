# Swin-B dual H600 readout and resume-state proposal (CPU only)

**No change to queued #146 or running #145.** The fixed 10-epoch endpoint,
approved original native100 H600, queue order and asset SHA remain unchanged.
These independent files execute no model forward, fitting, H600 evaluation or
production. A separate approval would be needed for another export, scoring,
checkpoint integration or a restart.

## 1. One forward, two candidate contracts

Keep the original full-image RGB/1024-area Swin-B endpoint. Call the frozen
backbone/neck and query head **once** per image. Keep the resulting tuple from
the final classification and sigmoid box layers. The existing unmodified
head `get_bboxes(*outputs,…, with_nms=False)` produces **native100** at its
original dtype and order for the isolated score. Do not use a prefix of a new
bank as the native100, even when the tensors look similar: TopK ties at
different K are not guaranteed to share row order. The current legacy
copy's precision decorator names do not match its signature; when the live
output is BF16, preserving native dtype matters. Do not silently change that
original contract.

The **fusion raw300** bank consumes the final `[300,12]` query/class logits and
`[300,4]` sigmoid boxes separately. Cast those existing outputs to FP32
*before* sigmoid, scale and clip in the actual aspect-preserving resized
frame, normalize bounds back to image dimensions, and compute the sorted
Top300 of all **3,600 query×class** alternatives. Replicate geometry when
two retained labels share one query. Do not choose one winner per query or
reshuffle candidate ties. Output each row as
`[class,cx,cy,w,h,score]`, with separate `(query_id,class_id)` lineage in
native raw300 order. Neither branch adds confidence calibration, NMS,
witness roles, duplicates as extra source votes, or top100 to the fusion
branch. The old pipeline later applies its own fixed ingress NMS70 and
score cut. BF16-to-FP32 here is a postprocessing choice; it cannot recover
lost FP32 network logits. C3's upstream full FP32/square resize and Swin-B's
BF16/aspect resize remain different model properties, not claimed equivalent.

[CPU fixture](CPU_FIXTURE.json) ran the actual unchanged official native
decode methods, extracted from their pinned source without loading the
model, on synthetic FP32/BF16 logits/boxes. It matched original native100
boxes and labels bitwise, preserved BF16 native output, and verified exact
raw300 scores and identities. In the high-confidence stress case only **25
queries** supply the 300 rows; collapsing to one label per query changes the
experiment. Native Top100 and fusion Top300 remain separate at tie boundaries.
Invalid box/score/identity stops the export rather than inventing a row,
clipping again outside the native rule or weakening the format. Runtime GPU
adapter, frame/order witness and exact native100 identity still need one
approved real forward; the fixture did not execute a detector.

### Locked comparison, no H600 outcome inspected

The lawful role match is V38's direct whole-image RGB **C3 ×4** member. Replace
that single named bank with Swin-B raw300, apply the same native classwise
NMS70 on both, hold all other banks, total weights, expansion branches,
R6/R7 witnesses, RealCredit, evaluator and eligibility fixed. Existing
`research/rpsb_final60_pool.py` explicitly implements this kind of C3
replacement. **Do not replace the separate ECDet ×2 member** or stack
Swin-B raw300 and native100 as different votes. Require C3 present exactly
once and unchanged reference rows from the approved mature comparator
assets, with the historical NumPy/Python evaluator environment; tie drift or
a different recipe means *no scored pool contrast*. Use the two following
fixed references together, not a winner selected from H600:

- P2E2 = `V38-dual22-control-ECDet2`, archived prediction SHA256
  `bad2f3f74ac570b9d6f6c877d829e68394c411389bfee2fd4b675db6db89e52a`.
- P13E2 = `V38-dual44-control-ECDet2`, archived prediction SHA256
  `fc88e8a49c6ce3b41ea725a8a453f8d423f84f816babfd763a6b53c12d7986b1`.

These digests were recovered from the old official result metadata and
matched to the artifact bytes; no candidate or reference scores were
interpreted. Old C3 source SHA256
`168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc`,
fixed Final100 EMA, Train1400, no H600 training images, historical H600
development-selection bias. Preregister native100 result, both paired
replacement deltas, scene-paired intervals and gained/lost real matches. Do
not infer an increase attributable solely to the backbone or confuse pool
replacement relative to C3 with production or external confirmation.

### Cost and approval

A future two-readout export does **not** add any backbone/neck/query forward
if authorized to replace an unstarted export: only TopK/box decode and output
I/O, about **0.42 ms/image on the tiny CPU fixture including its comparison
work** (not a GPU claim), 600×300 rows, ≤7 MiB as packed float32 candidates
plus lineage, or conservatively +40 MiB as JSON with identities. There is
no recoverable raw tail after #146 only saves native100. With that job
unchanged, requesting raw300 later means one additional epoch-10 H600 pass
(no retraining, no retroactive reuse claim). Recommend at most **12 GPU min**,
≤12 core-min for dual export and serialization, ≤20 separate core-min for
replaying and scoring the two fixed paths, GPU service wall ≤18 min and CPU
service wall ≤25 min, export host ≤8 GiB/7.35 GiB reserved, reducer ≤5 GiB
and ≤0.30 GiB new disk, no swap. These are planning ceilings, **not sampled
whole-run numbers**; same previous memory locks. First 32 images count
toward the budget and must project whole stage with reserve. No automatic
test, model choice or production conversion if approved.

## 2. What current #146 actually saves

`formal_transfer.py` saves a full standalone tensor-only
`model.state_dict()` to `final-native.pth` **after all 7,000 updates**. It
includes frozen parameters, live parameters and native buffers. It is an
inference checkpoint, not an epoch/mid-epoch restart file. The external
completion receipt records the 7,000 count (10-canonical-epoch identity
through the permit); rolling progress records the observed epoch and update.
Neither contains AdamW moments/steps, LR scheduler state or next cursor,
Python/NumPy/Torch CPU or CUDA RNG, deterministic sampler position or
DataLoader iterator state. No trusted exact continuation exists if #146 is
interrupted. Its FIFO has no resume argv. Preserve terminal or legally
pathed artifacts and report failure, not an invented optimizer continuation.

### Proposed separate compact resume form

[`resume_state.py`](resume_state.py) is **unwired CPU-only prototype**.
Save at a completed optimizer update, no pending accumulation. Prefer an
epoch boundary to reduce writes and iterator ambiguity. Store exact live
parameters and all persistent buffers plus a SHA fingerprint of untouched
CPU-reconstructed frozen parameters from the pinned official transfer
(official SHA, code, Train1400, kernels and frozen specification). Save named
optimizer parameter groups, actual AdamW moments/steps/group LR, closed-form
warmup/cosine policy identity and next step, global step/epoch/offset from
the official image order, seed and digests of that epoch's order and
deterministic transforms. Store Python state, NumPy legacy RNG, Torch CPU and
each actually initialized CUDA RNG; no AMP scaler in the BF16 route. Save
metadata/binary atomically via temp, fsync file and directory, verify digest
before activation, preserve old valid state until the replacement is verified.

At restore, strict original CPU parent, frozen fingerprint, active names,
shapes/dtypes, buffers, optimizer group order and scheduler/iterator identity
must all match. The current sampler deliberately bypasses worker randomness
for input selection/flip; if resuming mid-epoch, rebuild and position the
worker iterator first so its seed initialization cannot advance the restored
main Torch RNG, then restore all RNG states immediately before the next
update. At a boundary restore first and create the otherwise identical
epoch iterator. Persist the full-data static split/ordering so this is neither
an exact arbitrary DataLoader-state promise nor a bypass of host admissions.
Blackwell atomic operators may still prevent GPU bitwise replay; a separate
approved matched restart witness is required before claiming true service
recoverability. Current synthetic CPU AdamW fixture showed exact next loss,
parameters and all Adam state tensors, not GPU equivalence.

Payload upper estimate: about 0.77 GB compact (live FP32 ~254 MB; moments
~507 MB; buffers ~4 MB; small metadata/RNG). Two simultaneous resume files
plus existing full inference model (~504 MB) total about 2.04 GB **decimal**
(~1.90 GiB) before logs/overhead, close to the previous 2 GiB cap. Do not
add this to existing authorized disk; future choice is one rotating recovery
companion, capacity precheck and verified publication sequencing, or request
an additional 0.5 GiB. CPU/future filesystem copy, frozen fingerprint,
Torch serialization and admission overhead are unknown on the host; typical
planning 2–8 s per boundary and <2 CPU core-min in total, not measured. The
authorized #146 does not save any of these recovery states.
