# Route B · native Co-Deformable-DETR Swin-B, standalone transfer boundary

This is the model researched on the teammate's RTX 2080 Ti in R46, not
five-scale Co-DINO Swin-L, and not the ECDet-X that produced R46 H600 AP.
The [R46 receipt](https://github.com/luqie0106/multimodal-object-detection/blob/62481357a6e738641a34318c07622c1d9ad47e57/docs/route2_evidence/r46_11gb_plan/RESULTS.md#co-detr-备选)
contains a downloaded public checkpoint and a synthetic operator probe, not
an earlier 12-class training result. We do not assume the separate teammate
host still has the asset or connect to that host.

## Identity and reproduction

- Canonical source: [Sense-X Co-DETR at `2665352`](https://github.com/Sense-X/Co-DETR/tree/26653521e47157fdd819e764b4bb949057ea9f3b);
  code [MIT license](https://github.com/Sense-X/Co-DETR/blob/26653521e47157fdd819e764b4bb949057ea9f3b/LICENSE).
  The [pinned official config](https://github.com/Sense-X/Co-DETR/blob/26653521e47157fdd819e764b4bb949057ea9f3b/projects/configs/co_deformable_detr/co_deformable_detr_swin_base_3x_coco.py)
  specifies Swin-B V1, width 128, depths [2,2,18,2], window12, ImageNet-22K Swin
  backbone origin, full COCO detector trained 36 epochs. [Official model zoo](https://github.com/Sense-X/Co-DETR/blob/26653521e47157fdd819e764b4bb949057ea9f3b/README.md#co-deformable-detr)
  reports COCO box AP57.5 for the 300-query 3× model, not local MMD AP.
- Exact old local copy was not present under checked Mac/TX project/weight/archive
  paths. Downloaded directly once from the
  [R46 author's official Drive release](https://drive.google.com/file/d/1uX-9_Eb38FBjyA5HCkEeBwm_TWRRMAFX/view)
  on Mac (rate cap 8 MiB/s), **507,000,751 bytes**, SHA256
  `56b80502c1b57cd8ffe272c66fb005158d4a25243102dd1a4396d98d5af7b2ba`,
  exactly matching the R46 publication receipt. No competitor/custom checkpoint,
  alternate mirror, or external labeled training dataset is used. The model
  archive is not in Git. MIT is the repository license; checked source
  and the owner's scope distinguish this official existing pretrained asset
  from introducing external data in MMD training.
- Create an independent environment using [requirements-mac.txt](requirements-mac.txt);
  actual Apple arm64 Python 3.9.6/Torch2.7.1/TV0.22.1/MMCV1.5.0 pure Python,
  not the old SM75 CUDA binary. Keep the shallow pinned upstream checkout
  separate. [route_b.py](route_b.py) checks the unmodified upstream tracked
  tree, checkpoint hash/byte count and loads with `weights_only=True`.
  Build the exact native legacy model, resetting only the 20 class-shaped
  tensors (14 query classification, 2 RoI classification, 2 class-specific
  RoI regressors, 2 ATSS classification). Inherit and verify exactly 693
  parameters/buffers; no missing/extra state, no silent dropping, skip,
  class-shape heuristics or replacement.
- Real witness is one deterministic member of the authenticated Train1400
  annotation SHA `c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694`.
  The private image/labels are not included. The witness envelope contains
  fields `data='MMD fixed Train1400', annotation_sha256, image_sha256,
  width, height, labels, base64`, where labels are class0–11 and COCO xywh.
  Auto-select first authoritative image ID with ≥4 annotated noncrowd rows
  spanning ≥2 classes; no H600 or Test1000. Input uses original RGB components
  and normalization/padding semantics, native aspect geometry at 1024² area.
  The CPU update fixture uses 192² area solely to bound the engineering
  check; it does not shrink any graph component. It cannot be a GPU resource
  or throughput estimate.
- Run `bash run_cpu.sh PYTHON PINNED_SOURCE WEIGHT TRAIN1400_WITNESS frozen NEW_DIR`.
  For an already-validated full-size feature interface, the alternative stage
  can use `cpu_witness.py --profile last-stage` without
  `--native-feature-witness`. Scripts never start a service or a multi-step
  training run; the direct test runs one engineering update and does not save
  a fitted checkpoint.

## What changed, and what did not

Swin-B retains the native stride 8/16/32/64 neck feature hierarchy, 300
learned queries, six encoder/six decoder layers, all original RPN, RoI, ATSS
and both positive-coordinate auxiliary decode paths. No source-level local
architecture fork. In frozen mode, the original Swin eval graph is under
no-grad BF16 with no autocast cache; tensors remain FP32. All downstream
components remain trainable. A separate last-stage option unfreezes only
the two native final Swin blocks and norm3, using real non-reentrant
checkpoint replay; early stages stay in eval/FP32 storage, with no new logits
or geometry pathway.

Legacy autocast decorators were written for fp16 and are not assumed to
handle modern BF16. [ops.py](ops.py) preserves the same coordinate/score
formulas with an explicit FP32 loss, matching, sampling, and NMS boundary.
For CPU it calls **MMCV 1.5's unmodified PyTorch MSDA reference**, with
verified output/gradient parity and an explicit cast back; RoIAlign/NMS only
use matching torchvision semantics. Other precision changes and unrelated
operations are not silently substituted. The first engineering attempts
reached true RPN proposals but the wrapper cast nested legacy
`ConfigDict` to plain Python dict; preserving its existing type fixes only
that API boundary. No optimizer update occurred in those attempts.

CUDA is fail-closed. It requires A's separately qualified
`fused_msda.apply(value, spatial_shapes, level_start_index, sampling_locations,
attention_weights, im2col_step)` and `layout`, using the actual image
pyramid's native ordered host sizes at the two official constructor sites.
There is no silent fallback to the expensive legacy op or another math
recipe. The current CPU run cannot attest CUDA correctness or memory.
[Separate GPU admission proposal](GPU_ADMISSION_DRAFT.md) is unapproved;
do not auto-enroll Route B or wait inside the running TX queue.

## Status boundary

Isolated Mac-only CPU engineering, no GPU, no production, no new AP or
H600/Test1000 use, no queue changes or main edits. Neither this engineering
probe nor the older R46 probe shows that Swin-B improves AP or qualifies as
an immediately usable MMD detector.

## Executed receipts (both CPU profiles exit 0)

| Check | Frozen | Last-stage only |
|---|---:|---:|
| Effective one-batch engineering AdamW update | 1 | 1 |
| Trainable parameters | 38,176,242 | 63,404,594 |
| Trainable Swin parameters | 0 | 25,228,352 |
| Python process CPU seconds | 54.839 | 26.172 |
| Python wall seconds | 55.291 | 26.594 |
| Host peak RSS | 2.310 GiB | 2.004 GiB |
| Real FP32 decoder/encoder Hungarian calls | 7 | 7 |
| Original MSDA CPU reference / RPN NMS / RoIAlign calls | 24 / 1 / 1 | 24 / 1 / 1 |
| Frozen bytes unchanged | yes, whole backbone | yes, early layers and buffers |
| Native stage 3 block forward calls incl. checkpoint replay | n/a | 2 each |

Frozen witness ran true 1024²-area RGB input `1×3×768×1365` through native
backbone/neck: H×W **96×171, 48×86, 24×43, 12×22** (21,840 sites). The
smaller actual 144×256 supervised input legally supplied nine GT and
got finite gradients, changed weights in all declared heads plus both
auxiliary query loss routes. The last-stage witness independently met
those checks, updated the final two Swin blocks and their output norm,
with the same verified checkpoint start. The last-stage parameter delta
adds 25,228,352 trainable parameters, representing about
288.7 MiB of FP32 gradient+AdamW moment
storage before activations; not GPU peak evidence.

[Frozen receipt](evidence/frozen-cpu.json) · [Last-stage receipt](evidence/last-stage-cpu.json)
· [Operator equivalence/layout checks](evidence/operators-cpu.json)
· [Earlier CPU failure receipts](evidence/recovered-cpu.json). Original
model/output files, training-image pixels, boxes and labels are not in Git.
