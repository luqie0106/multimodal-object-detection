# Co-DINO Swin-L Train1400: formal transfer request

**CPU preparation only. No approval file, queue entry, GPU use, training or
evaluation was created by this change.** Reuse [#142](../fused_msda_route_a/live_admission/RESULT.md)
as the one real GPU admission. The older 600-second engineering authorization
cannot be used for this proposal, and no kernel parity, extra smoke, tuning or
optimization is scheduled here. The public PR is unrelated to this private
formal experiment.

## What is frozen

- Swin-L exactly from the official 946,099,183-byte O365→COCO parent
  `614254c94b57acbff6a4448f7aa5d6315f8483b115438796e2606ce7a62712fe`;
  same checkpoint reset keys as #142 (20 dataset-specific classifier / DN /
  RoI tensors). Frozen entire Swin-L in eval/no_grad, original FP32 resident
  weights, BF16 AMP. All other 39,625,585 parameters remain trainable.
  Unchanged native 900-query Co-DINO: original neck, six encoder and six
  decoder layers, DN, RPN, RoI and ATSS/full auxiliary loss paths. Existing
  non-reentrant RNG-preserving encoder recomputation and local FP32 loss,
  matcher and MSDA precision boundaries are reused. No CPU activation
  offload, GradScaler, EMA, changes to aux heads, new CUDA binaries, new NMS
  or smaller model.
- Train pixel and annotation authority: pinned Train1400 RGB only and
  exact twelve-category label order in `asset-pins.json`. The storage is
  named Train2000, but the code opens only the Train1400 annotation
  membership. The inspected training manifest had 1,400 unique images,
  10,389 annotation rows and max 66 GT rows/image: 1,300 images are
  1920×1080 and 100 are 640×360. Both resize with the unchanged area
  1024² formula to 1365×768. Native BGR input/data preprocessor,
  aspect preservation, coordinate rule and #142 alternating horizontal
  flip remain. No crop/scale sweep, no external image input.
- Six complete passes (4,200 effective updates), fresh seed 46; deterministic
  epoch permutations and the original alternating flip in worker order.
  Batch one, accumulation two, two pageable workers/prefetch one, one
  numerical thread per worker, consumed input pinned once, no extra GPU
  buffer. Trainable-only FP32 fused AdamW, betas .9/.999, WD 1e−4,
  norm clip .1. Peak LR 1e−5 matches the only verified learning rate; one
  200-update linear warm-up (1e−6→1e−5), then cosine to 1e−6. This is a
  prospective fixed transfer dose, not the official 16-epoch large-batch
  recipe or a claimed optimum. Last epoch only, no validation callbacks,
  best selection, inherited optimizer, or EMA. A complete epoch has a
  durable compact non-backbone state + optimizer, CPU/GPU/Python RNG and
  update anchor; recovery is boundary-only and separately authorized.
  Final is a separate compact resumeless export endpoint with the same
  official parent digest. Do not select an earlier boundary on H600.

## Independent release and resource proposal

| Budget | Proposed hard limit |
|---|---:|
| Train GPU lock | 240 min |
| One post-training H600 native export, only if explicitly authorized | 12 GPU min |
| Total GPU | 252 min |
| Total service wall (training/export plus CPU tail, no queue waiting) | 280 min |
| CPU total / CPU tail | 450 core-min total / up to 18 CPU core-min for pinned scoring |
| Local disk (rolling state, final delta, native export/evidence) | 2.5 GiB |
| Process memory / swap | dynamic 10 GiB high bound / up to 1 GiB swap, original host-pressure rules |
| CUDA allocator reserved | 7.35 GiB, inherited #142 stop |

#142's four measured updates took 2.665 / 2.670 / 2.820 / 3.014 s
(median 2.744885, 0.7286 images/s). Thus one 700-update epoch is **32.0
min extrapolated** and six are **192.1 min** before file/IO or crowded-target
effects. At the slowest of those four measurements the estimate is 211.0
minutes. Training cap 240 provides 48 minutes against the median (25%)
and 29 against the sample maximum. Neither is a guarantee. The 12-minute
export cap is an unmeasured planning allowance: 600 inference-only images
would need ≥0.833 images/s after setup. This is below a typical elimination of
backward cost, but native CPU soft-NMS and I/O were not timed for export.
The same frozen model's one sampled-shape peak was 6.9231 allocated /
7.2754 reserved, just **76.4 MiB** below the original reserve gate; full
dataset target/candidate density can materially change this. Each real
microbatch checks the existing reserved ceiling, without waiting for epoch
end; record throughput from the first 40 real, counted updates, no duplicate
GPU probe. Any cgroup pressure, device OOM, graph/identity loss, deadline
or numerics fault produces an engineering stop and preserves the last
complete epoch, without automatic retry/fallback, precision change,
dose reinterpretation, or H600 scoring of a different epoch. The original
systemd dynamic guard (3 GiB ordinary / 2 GiB emergency, PSI/paging and
reserved memory for other active sidecars) remains required. Enroll only
after the controller enforces persistent exclusive shared GPU lock,
elapsed/cgroup CPU/disk/host/RAM/SWAP ceiling and actual stopped-service
handoff. Do not reuse the short-admission launcher or its elapsed guard as
the wrapper.

Required CPU preflight **before any future enrollment or GPU lease**: use
the [existing 08bb0ffc SHA preflight](https://github.com/luqie0106/multimodal-object-detection/blob/08bb0ffc5cd93f80f3a42fcca44034e7bc65bf3c/docs/ASSET_SHA_PREFLIGHT.md)
against the exact committed `asset-pins.json` and immutable release pin.
Do not infer expected hashes from the current leaf. The manifest traverses
only regular critical files: official weight, training annotations, approved
CUDA cubin+build metadata, current Torch bridge/feed/freeze, two operated
overlay files, and shared host guard. Existing audited upstream tree and
symlinked config closures are inherited from #142, not re-resolved to
different source trees. Cap the one preflight read at 1 GiB; do not hash the
whole image corpus or re-run existing true CUDA parity.

```sh
python3 -B research/codino_swinl_tx_20261217/formal_transfer/formal.py plan
# Example required pre-enrollment check after owner approval:
python3 -B /path/to/verified/asset_sha_preflight.py \
  --root /home/luqie/projects/mmd --git-repo /path/to/verified/checkout \
  --git-commit "$APPROVED_FULL_COMMIT" \
  --manifest research/codino_swinl_tx_20261217/formal_transfer/asset-pins.json \
  --max-total-bytes 1073741824
```

The checked-in entry makes no queue calls. The future independent GPU
wrapper must set the inherited exclusive lease environment
(`MMD_CODINO_DISPATCH_PID`, `..._FD`, `..._TICKS`, `..._GPU_T0`),
`CUDA_VISIBLE_DEVICES=0`, `NO_ALBUMENTATIONS_UPDATE=1`, and invoke:

```sh
/path/to/fusion/python -Bu formal.py train --root /home/luqie/projects/mmd \
  --out "$NEW_TRAIN_ARTIFACT_DIR" --approval "$REVIEWED_TRAIN_AUTHORIZATION" \
  --gpu-seconds 14400
```

A distinct authorization binds owner message, stage, exact code/plan/manifest
SHA and allotted seconds; historical approval for #142 cannot satisfy it.
Use the ordinary outer clean terminal guard to record real stop before
releasing GPU. No authorizations or placeholder successful receipts are
included here.

## Fixed H600 evaluation proposal

If approved with training, authorize the **separate post-training phase**
without opening H600 during training. Only the fully completed locked
epoch-6 endpoint may supply native H600 candidate export. The export manifest
contains just the 600 authoritative image IDs, filenames and dimensions
(no GT fields), disjoint from the Train1400 image identity. A separate
authorization binds that manifest SHA and the real final checkpoint SHA
before execution. Use exactly one native full-image RGB pass, BF16, query
inference with original fixed native max300 and soft-NMS .8, no TTA.
Export retains source-pixel XYXY, zero-based classes, exact returned row
order and scores with image ID. Partial exports are never scored. Known
official host uses a CPU Soft-NMS bridge, unchanged. No predicted-box
comparison to learn or choose a different evaluator.

- Use the existing canonical full-12-class AP scorer, same per-image final
  cap 100 and published score/box interface. Report standalone native AP,
  the current pre-SAM mature reference and one same-identity substitution
  in each of **P2E2 and P13E2** only. Proposed common C3 direct RGB slot,
  retaining its original slot weight, unchanged route count/other streams,
  credit and downstream WBF/NMS/Top100. Prove that both sources really include
  the same slot and specify the native-view pairing and row-contract from
  their pinned end-to-end scorer before release. If a same-view one-stream
  slot does not exist in both or exact baseline cannot be replayed, retain
  standalone AP and mark this joint comparison blocked; do not pick another
  slot using H600, fabricate paired views, alter aux routes, or reuse SAM
  prompts for changed geometry. No new SAM, Test1000, production or weight
  search.
- H600 GT is opened solely by the fixed CPU evaluator **after** the native
  export is frozen. Predeclare full mAP50–95/paired scene interval as the
  primary outcome, report stages separately. AP50/75/90/95, strict unique
  rescue/damage, scene overlap and per-class AP are useful diagnostics, not
  separate rejection gates. Existing Train1400/H600 is image-disjoint, not
  presumed scene-disjoint. No model/epoch, threshold, blend or TTA selection
  from H600. None of the estimates or H600 comparisons are leaderboard
  gains. No auto production even with positive results.

**Remaining before any formal start:** actual independent owner release,
current runtime memory/cgroup preflight and fixed maturity replay binding.
CPU prep and previous engineering admission are not a formal training result.
