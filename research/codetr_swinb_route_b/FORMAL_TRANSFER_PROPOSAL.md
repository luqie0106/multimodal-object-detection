# Swin-B native transfer: CPU prepared, no new GPU authorization

Use the exact original Co-Deformable-DETR 3× COCO checkpoint, the actual
four-level stride-8 native graph, 300 queries/12 classes, and all RPN, RoI,
ATSS and both positive-coordinate auxiliary paths. Keep the previous 1024²-area
true RGB aspect/native affine convention, 2 accumulated B=1 microbatches,
BF16 with FP32 master weights/Hungarian/losses/NMS/sampling. No architecture
cut or placement change. Reuse the **same #143-certified SM120 binary** and
native metadata path; do not rerun A's operator parity. [#143 completed
proof](https://github.com/luqie0106/multimodal-object-detection/blob/6d11b212a84d9749843fa57e2a77ff44360a7d74/research/codetr_swinb_route_b/TX_RESULT.md)
was frozen transfer only (3.71 GiB peak reserved, second update 0.904 s),
not any new profile, training-time forecast, or AP result.

## Executable profiles and evidence

[Native profile boundaries and optimizer groups](transfer_profiles.py)
· [bounded probe, fixed-clock training and locked native export entry](formal_transfer.py).
Current preparation authorization explicitly **cannot** invoke these CUDA
entry points. A later separately approved hashed permit, exact file/cubin SHA,
original exclusive GPU-lock lease, scoped systemd service, deadline and
actual signed #143 identity are required. This commit creates no permit,
systemd service, queue item, training asset or evaluation result.

| New profile | Trainable total (including full detector heads) | Trainable backbone difference vs frozen #143 | Gradients FP32 maximum | AdamW two FP32 moments | Real native checkpoint regions |
|---|---:|---:|---:|---:|---:|
| Last stage | 63,404,594 | +25,228,352 | 253,618,376 B | 507,236,752 B | 2 final Swin blocks |
| Last two stages | 122,402,130 | +84,225,888 | 489,608,520 B | 979,217,040 B | 18 + 2 blocks |
| Full Swin-B | 125,056,362 | +86,880,120 | 500,225,448 B | 1,000,450,896 B | 2 + 2 + 18 + 2 blocks |

All retain 500,225,448 B total FP32 parameters and 3,981,312 B native
buffers; these already exist in the frozen profile. Per-trainable-tensor
fused AdamW step scalars add at most 1,544 / 2,500 / 2,756 B respectively.
No extra FP32 master copy, weight averaging, AMSGrad, offload or EMA
activation reserve assumed. PyTorch creates optimizer moments lazily for active
parameters only. Compared with the preceding option the extra gradient +
moment capacity is ~675 MiB for last-two, but only ~30 MiB for adding the
first two stages. **That is not a VRAM forecast**: full unfreeze starts
saving/recomputing the much higher-resolution early features and workspaces.

Frozen stages remain eval with no gradients, outside AdamW; we do not alter
their forward contribution. Selected stages retain native DropPath and use
non-reentrant block checkpointing with RNG/autocast preservation. Proposed
differential AdamW base rates: newly reset category-shaped heads **1e−4**;
inherited detector **2.5e−5**; Swin final to first stages **1e−5, 5e−6,
2.5e−6, 1.25e−6**. Lower rates preserve early pretrained RGB features,
while category tensors newly initialized for MMD deserve the fastest updates.
Generic weight decay .05 except bias/norm/scalar/relative-position table
parameters; clip .1, FP32 opt state. No LR or profile sweep is implied.

[CPU receipt](evidence/transfer-cpu-profiles.json): true pinned weight-loaded
parameter tree above. Last-two and complete backbone paths saw real gradients
in every enabled Swin stage on a bounded synthetic CPU input; all **20/24**
blocks replayed exactly once during backward, frozen parameters were
bytewise unchanged, and no optimizer step was performed. Existing last-stage
true CPU optimizer receipt is reused, not repeated. The new small fixture
cost 25.489 core-s / 26.349 s wall / 2.275 GiB peak RSS.
[Additional CPU input/output contract](evidence/transfer-cpu-contract.json):
the real Train1400 image's 1024-area input is byte-identical to the accepted
old ingest; hflip is checked, native ranked geometry export preserves score
ties, and the CPU-only approval token fails closed. There is no H600
image, prediction or label in these tests.

## Suggested decision ladder, subject to separate approval

1. **First and normally only immediate GPU ask: last stage.** One fixed
   10-update probe on actual Train1400 images, both first cold steps included
   for correctness and the remaining eight measured separately. Do not stop
   on proxy quality; stop on class/query/gradient/precision/shape/old-cubin
   identity mismatch or budget breach. Both true optimizer changes must
   reach original detector paths and the two checkpointed Swin blocks.
   If the first two cannot cover remaining work with 20% reserve, stop before
   launching the remainder. Proposed hard limit: **GPU 6 min, CPU 10
   core-min, wall 10 min, RAM 9 GiB, CUDA reserved 7.35 GiB, disk +0.25
   GiB**, existing host pressure/GPU lock, max one independent service and
   no automatic long continuation. Actual engine RAM/VRAM are unknown.
2. **Compare last two only if it changes the investment.** At most one
   separately approved same 10-update qualification, same resource ceiling,
   only if there is a documented feature-adaptation case and measured
   terminal last-stage reserve leaves room for the larger moments and
   activations (practical starting bar: ≤6.2 GiB). If the smaller profile
   fails on memory/throughput, do not launch the larger one to salvage it.
   Prefer the smaller profile if both qualify. Choose for compute and prior
   mechanism, never according to an H600 outcome.
3. **Full remains a separately costed exception.** Its first qualification
   would only verify two genuine steps and full early-stage replay, same
   peak guard, with no scientific stage or stable estimate. Do not run it
   as part of the proposed short ladder and do not qualify long training
   directly from those two steps. Consider only if upstream RGB adaptation
   has a stronger mechanism case after the partial path, and a later
   steady window can establish a real budget.

Training needs stable post-first-two performance, not the fastest one-step
extrapolation. The probe writes first two cold times and the eight observed
steady samples, their median and slow-end readout. A proposal for one
10-epoch full-data transfer needs **20%**-buffered
`1.2 × (7,000 × median steady update + 600 s)` within **210 GPU min**
and ≤6.75 GiB observed reserved (0.60 GiB cushion under the hard cap). If
results exceed the cap, report rather than reducing input, changing
optimizer, or pretending eight updates certify convergence. Pick one profile
before fitting.

## Signed future fixed-endpoint training/validation shape

- Propose **10 epochs / 7,000 effective updates**, one 46-seeded trajectory,
  RGB official Train1400 only (pinned annotation digest), each image once
  per epoch, fixed aspect/resize and deterministic horizontal flip; no H600
  effect on schedule, state, model selection or early stopping. 350-step
  linear warmup from 2% to 100%, then cosine toward 10% of each fixed group
  rate. Engineering checks: first two steps, throughput/loss receipt and
  resource guard during the training clock, epoch-5 logs only, then one
  fixed epoch-10 native checkpoint. No shadow EMA and no best-on-H600.
  The minimal entry preserves final state, rolling logs and failure receipt,
  not an automatic old-state restart path. Typical competitive viability
  is unmeasured, including whether the proposed dose is enough for newly
  reset 12-class rows.
- Proposed separate training hard ceilings: **GPU 210 min, CPU 350
  core-min, service wall 245 min, host 9 GiB, CUDA reserved 7.35 GiB,
  added disk 2 GiB**, outside included immutable seed assets, same exclusive
  service and host guards. Forecast using actual profile pace with 20% safety.
  These are limits to approve later, not consumed and not new resources now.
- Separately seal the image-only H600 manifest and verify all 600 image
  stems are distinct and disjoint from the Train1400 list. H600 is a reused,
  image-disjoint evaluation domain with potentially overlapping scenes,
  not a fresh independent confirmatory set. If the existing authoritative
  grouping is available, report the predeclared scene-new vs scene-overlap
  results descriptively (do not choose a model, class rule or route from them).
  Export only the fixed epoch-10 native endpoint in one no-flip stream, at
  most 100 boxes/image, using original query top-k ordering and coordinates
  normalized in the native resized frame. Do not run RoI/ATSS auxiliary
  heads as extra votes. An independently approved H600 export/official score
  could use **≤12 GPU min, ≤20 CPU core-min, ≤30 min wall, ≤8 GiB host,
  ≤7.35 GiB CUDA reserved, ≤0.35 GiB added disk**. No Test1000 until a
  different explicit production approval.
- Score one native stream against existing eligible mature single-parent
  readouts. For actual usefulness, preregister equal-slot insertion into
  both P2E2/P13E2 (or the closest lawful mature pools if verified), not a new
  extra vote. Choose the replaced slot in advance using role and duplicate
  source ancestry, not H600 scores. Compare the unchanged anchor vs the
  single fixed replacement at identical total source mass, real credit and
  output capacity. Report official **mAP50–95**, paired intervals, realized
  unique matched instances and same-GT damage/redundancy; AP90/AP95 are
  diagnostics, not standalone vetoes. A standalone AP improvement or more
  cached candidates does not demonstrate pool diversity. If reduction to a
  valid equal-slot comparison is impossible, report the terminal native
  result only. Lock the recipe before looking at H600. Never infer online
  gains from this validation. No automatic production or leaderboard entry.
