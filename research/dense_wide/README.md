# W: one 960×1728 Dense1400 full-image adaptation

**Cold prepared, not admitted for GPU.** [Preregistered main@5a6b553 §5](https://github.com/luqie0106/multimodal-object-detection/blob/5a6b553c7044417ef49a14a8bfcd00b6f189847a/docs/MMD_Astra_round2_detector_20261219.md#5).
No changes to L-R, Swin-B, queue, production, training environment or Test1000.
No full W fit or H600 candidate export was performed.

## What changed and what did not

Old deployed HybridEncoder enumerates a W×H mesh even though actual features
flatten H×W. The square-trained channels are row sine, row cosine, column sine
and column cosine: on a square the old first coordinate traverses rows. Use
the actual H×W mesh, keep original FP32 frequency/channel order and install
the builder before instantiating the original YAML. Both dynamic training
and the inference positional cache call this one function. Cached positions
are not checkpoint tensors. Only the Decoder's derived anchors/valid_mask are
replaced at initial EMA loading. Actual grid sizes are 120×216, 60×108, 30×54;
the native anchors decode 34,020 rows and remain unchanged. RoPE is untouched.

The true existing 1280-clock transforms are reused before changing Resize
and eval_spatial_size; no Mosaic/MixUp, batch1, single worker, unchanged
augmentation and original legal-border ULP repair. Real train/export tensor
contracts are 1×3×960×1728. Export uses BF16 forward, original FP32 prescale
logits/boxes, real native PostProcessor on original [width,height], then
unchanged 0.001/NMS70/Top100, with the raw Top300 bank preserved separately.
H600 export is geometry-only, writes sealed 30-image chunks before any CPU
score, no re-export of valid prior chunks and no Test1000.

## CPU evidence and what remains unverified

[Mac output](evidence/mac-exact-encoder-probe.json) comes from actual
byte-exact TX HybridEncoder class, dynamic training and cached-eval forwards
at the real three spatial grid sizes (32-feature CPU fixture), plus the
real native Decoder anchor method. Both position vectors and 40×40 original
256-dimensional FP32 output match bit-for-bit. Flatten indices 53/54/1619
map to **(0,53), (1,0), (29,53)**. Original anchors agree static/dynamic
and denominators are checked in native method. 0.90 s wall / 0.87 core-s.
Mac has torch but no torchvision, so unused box_area import is a fail-on-call
stub; not used for actual encoder computation. This was not an image
forward or optimizer/admission result. True one-image loader/whole
detector FP32/BF16, parent re-read, reshape-safe loss, and first32 runtime
remain future entrance checks; do not launch GPU based on the fixture.

No copied dependency added to the project or Mac installation. A signed
native permit, actual isolated 9 GiB/zero-swap cgroup, and finite end time
must be separately bound by the sole operator after approval. GPU worker
child must inherit the original GPU lock and native task token. This branch
does not issue that permit, register any job, or offer alternate GPU access.
The fit and export interpreters run as bounded native lifecycle stages
(or export recovery only after official release). An unsealed export chunk
requires operator review: the runner fails closed instead of skipping it or
automatically repeating it; intact sealed chunks are never regenerated. Scoring is a detached
CPU operation; no shared L-R or B scheduling changes.

## Dose, real operations, and later comparison

One W model from the original Dense1400 E50 EMA 3bf95f4e…, not either
adapted 1280 or 1024. Keep all retained model state, remove dense_aux,
fresh AdamW, fresh EMA, lock BN, clip .1, original 200-step warmup and
six group LRs (2.5e−7/5e−6/5e−5 twice each), and exactly 7,569 successful
updates. The actual old 1280-clock image ID ledger is byte-pinned and
every update checks the absolute same image ID; same exposure is not
proof of pixel-for-pixel augmentation. Each complete 1,400-update epoch
and final partial 7,569 endpoint independently CPU reopens the full
raw/EMA/AdamW/RNG before rolling pointer changes. Stale or interrupted
partial epochs never become resumable. Checkpoint identity is distinct from
H600 export validity. Every invocation has a unique attempt identifier for
logs, candidates and receipts. A writer failure or verifier timeout cannot
block a later authorized same-boundary attempt by filename collision; only
the atomic latest pointer is resumable, and exact named AdamW groups are
checked before restore. Old current state remains while the next artifact
is verified. One bounded write is reserved up front (850,000,000 B, vs
800,448,474 B actual old full checkpoint). If a large abandoned file makes a
THIRD full payload infeasible under 2 GiB, stop before replay and leave it for
the owner; there is no automatic cleanup or retry of failed files. The small
[Mac Torch fixture](evidence/mac-rolling-cold-probe.json) used the actual
writer/independent subprocess reader, tested timeout and interrupted
publication, a subsequent same-boundary close, bound disk and a NaN/infinite
hard-stop plus permuted optimizer membership. Not evidence of TX live or GPU
restoration. No extra epochs or GPU launches authorized.

The suggested 65 GPU-minute hard cap **includes** admission, checkpoint,
recovery or failure charge and H600 export; 6.8 GiB reserved, 9 GiB RAM,
zero swap, 2 GiB new storage, detached CPU 25 core-min. Historical same
parent 1280 p90 .363499 s/step, peak 4,471,128,064 reserved bytes and
45.00 actual minutes for 7,569. At 1.2× that p90, estimated 55.0 minutes
plus eight for export and ~1.6 for six CPU readback boundaries. The resulting
3,877.59 s leaves only ~22.4 s before initial startup/hashes; feasibility
is fragile and not established. These are estimates; first32 within 7,569 forces stop rather than reducing shape or
dose. The currently approved scope is **preparation only** and has no
permit or GPU enrollment. Future sole operator binds separately approved
native job, current exact lock/token, actual scoped cgroup and monotonic
and wall limits. No queue manipulation occurs in these files.

Evaluate only against sealed 1280-clock E05 single and two frozen-pool
questions: same ECDet ×2 slot and add ×2 alongside the unchanged IRX pool.
Do not new-vote XFinal, rescore old controls or scan inputs. Mature replay
candidate binding and independent review remain before any formal score.
