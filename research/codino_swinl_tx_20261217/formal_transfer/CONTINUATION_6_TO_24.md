# Swin-L 6→24 extension (proposal, not enrolled)

**No training, inference, new queue item, modification of #145, or large
artifact copy was performed for this proposal.** It depends on owner
approval and on a real e6 resume artifact. The original experiment and
its H600 score remain separate, unchanged work.

## Real #145 evidence before e6

At 17:15 Beijing on Dec 18, #145 was still active in epoch 6, around
3,821 / 4,200. The last *published* file inspected was the rolling
`last_complete_epoch.ckpt`: **e5 / 3,500**, 475,921,413 B. Its same stable
inode was opened read-only; ZIP central directory and tensor-free pickle
opcodes confirmed the real top-level e5/3,500 counters, non-backbone
parameters/buffers, optimizer and Python/Torch CPU/CUDA RNG. This did
not read large model tensors, copy the file or inspect H600 labels.
NumPy state and EMA were not present in the actual file. Do not relabel
e5 as e6 or claim e6 is already on disk. Boundary estimate: **17:32**
for train-end plus independently pending original e6 export/score.

Observed per-complete-epoch update medians **2.658–2.677 s**; recent 150
steps median 2.659 s, p95 2.670 s. Whole progress history peak reserved
**7.33984 GiB**, only 10.4 MiB below the existing 7.35-GiB ceiling. At
17:15, live train cgroup CPU usage was 174.84 core-min at about
170.6 wall-min, peak RAM 7.83 GiB, swap peak **1.00 GiB** (cgroup cap).
Important risk, not spare room: reloading moments and sustained cache
pressure might stop a future segment. No loosening of the GPU or
host-memory guards is requested.

## Required checkpoint and exact continuation state

- Require a stable, published full-epoch `kind=epoch_training_state`
  plus `epoch=6, update=4200` from #145; bind official full digest, source,
  plan, data and independently recorded SHA of the sealed e6 file.
  Verify inactive producing service and checksum a private stable
  snapshot after successful publication. Keep compact `endpoint.ckpt`
  for inference only; it omits optimizer/RNG and is not a resume source.
- Reconstruct the exact frozen Swin-L from the original official weight
  and #142 immutable loader, including all buffers and aliases. Merge
  every trained non-backbone state key from e6 on the original
  architecture. Validate actual 356 optimizer slots/order; retain AdamW
  moments, per-parameter counters, betas, eps, weight decay, grad clip
  and accumulated batch size. Restore Python and Torch CPU/CUDA RNG
  before creating the next data iterator. No EMA existed, so encode
  `ema=disabled`; do not silently substitute EMA or start it mid-study.
- Historical e6 lacks the exact global NumPy state. Prior read-only
  audit traced the actual loader, RPN/RoI RandomSampler, DN, Co-DINO
  positive selection and Hungarian matcher: effective training draws
  use Torch/Python or fixed geometry; the stored NumPy RandomState
  pointer of RandomSampler isn't used for its draws. Thus we can
  propose a semantically equivalent boundary restore for this pinned
  path, explicitly conceding the unavailable bytes and no bitwise
  guarantee. Capture NumPy in all future checkpoints, with no claim
  it was recovered at e6. A stricter requirement for bitwise e6 resume
  is blocked by the missing state and CUDA nondeterminism.
- Preserve canonical 1,400 RGB images/class order, actual 1365×768
  1024-area full image, BF16 and local FP32 boundaries, native SM120,
  full auxiliary routes and frozen backbone. Use
  `random.Random(46+global_epoch)` on the same sorted IDs and original
  deterministic position-based flips; do not reset to epoch 1.
- **Current executable has zero resume support.** Under the six-epoch
  config, the staged `restore_cuda_epoch` correctly refuses an already
  complete e6 artifact. The new pinned future entry must validate the
  old e6 payload against the old plan, restore payload into the actual
  model and AdamW, then invoke the independent LR phase below. Do not
  bypass the helper's completion guard on the original task, edit
  current #145, or change its six epochs. No such long-train release
  has been implemented, started, evaluated or GPU-validated.

## One new LR phase; not trailing at one-millionth

Maintain the global effective update index (first new update is
4,201; last is 16,800). For LR math, use `j=0..12,599` for the
zero-based index in the **extension**:

```text
j < 200:      LR = 1e-6 + (5e-6 - 1e-6) * j/199
j >= 200:     LR = 1e-6 + (5e-6 - 1e-6)
                  * (1 + cos(pi * (j-200)/(12600-200-1))) / 2
```

This resets only the LR phase, not the model, momentum or AdamW bias
correction. First update remains continuous with the previous
1e−6 floor then rises over 200 updates to a conservative 5e−6 (half
the observed six-epoch peak); no additional rewarm at e10/e20 stops
and no H600-derived changes. The plan is a **new fine-tuning extension,
not an exact replay of the original schedule** and does not claim
the official 16-epoch recommendation transfers. The pinned
[official configuration](https://github.com/open-mmlab/mmdetection/blob/44ebd17b145c2372c4b700bfb9cb20dbd28ab64a/projects/CO-DETR/configs/codino/co_dino_5scale_swin_l_16xb1_16e_o365tococo.py)
uses a different full recipe: 16 epochs, 1e−4, step at epoch 8.

## Rolling protection, four durable milestones, one inference per endpoint

Keep a rolling compact epoch state for safe engineering interruption.
For e06/e10/e20/e24 write two **physically independent** files:

- `epochNN.ckpt`: full state including Swin-L, all model buffers and
  optimizer state, epoch/global step and horizon/LR phase, sampler
  identity, Python/NumPy/Torch CPU/CUDA RNG (e6 historical NumPy
  explicitly unavailable), original identifiers, no EMA.
- `epochNN.pth`: independently loadable raw model weights (not EMA):
  full Swin-L plus non-backbone weights and buffers; no optimizer,
  RNG, trainer dependency or reliance on a different artifact.
  Export via CPU materialization with the correct official aliases.
  Compare tensor keys/dtypes and held-fixed backbone identity, and
  seal actual digests. Files named by epoch never overwrite; create
  exclusive temp, fsync file and directory, publish by atomic no-replace
  or use a unique output directory. A partial pair is not a checkpoint.

Physically isolate GPU phases at e10 and e20: persist and stop the
training process before any inference, then release memory, seal
artifacts, and resume from the verified boundary without rewarm or
retraining. Do not run a second model simultaneously in 8 GiB.
A CPU completion may reconstruct both files from the finalized compact
state plus the old official tensor image. That avoids another GPU
copy or mutable EMA. At e6 reuse sealed #145 native H600 inference if
and only if the exact checkpoint/EP and evaluation asset identity match;
do not repeat the original forward. A missing e6 evaluation is reported
as pending/blocked rather than silently rerun under this extension.

At e10, e20 and e24, do **one** fixed native full-image H600 pass for
each distinct checkpoint. Its serialized original candidate rows,
coordinates, classes, scores, identity and order are reused by the
standalone scorer, fixed C3 replacement in P2E2/P13E2, all metric
pages and paired comparisons. Three different weight sets cannot
share the forward itself. Exact same mature REF replay, fixed 600
image IDs, holdout labels only CPU-only after seal, AP50/75/90/95
and mAP50–95 per class and overall, optional existing scene-paired
intervals. A failed candidate ingest/REF preserves standalone data
without inventing maturity scores. Do not select LR, intermediate
output or end time from the curves; e24 remains fixed final. No
new SAM, test inference, tuning or production.

For each epoch retain full scalar training loss summaries, LR at
start/end, update count, elapsed/median/p95 latency and resource
peaks (allocator allocated/reserved, cgroup RAM/swap/CPU, GPU lock,
disk). Check first real resumed update without repeating #142 parity.
If any phase fails, keep all sound earlier checkpoints; no automatic
recipe reduction or restarting with a new initialization. Track any
unsuccessful attempt toward the newly approved hard resources.

## Estimate and limits requested

At 2.66 s/update, 12,600 additional updates are **558.6 GPU minutes**
(9h19m) before initialization/save/verify. GPU training cap **675
minutes** (~21% margin); three fixed native exports **up to 12 GPU
minutes each**; total GPU **711 minutes**. Up to 18 CPU core-/wall-min
each for serial evaluation tails fits **840 total core-minutes**
against current ~1.02 core per wall minute. **780 service-wall minutes**
allows all phases serial and ~15 minutes of handoffs beyond the
literal 675+36+54 ceilings, excluding queue time. Retain host 10 GiB
dynamic max, existing 1 GiB swap request/guard and 7.35 GiB reserved.
No new GPU trial was performed to validate budgets, export times,
moment reload or peak memory. Production/other tasks are not
preempted; an actual available slot is a separate release decision.

Each self-contained checkpoint ~1.26 GB and independent `.pth` ~0.94
GB, yielding **~8.8 GB** for the four pairs. Include per-epoch compact
rolling (~0.476 GB, plus atomic temporary), optional materialization,
candidate/metric logs and tolerance: request **14 GiB additional
space** with low-disk protection, never delete other assets.
Observed SATA volume had **77 GiB available** before this preparation;
recheck immediately before any new release. The small metadata audit
created no large file.
