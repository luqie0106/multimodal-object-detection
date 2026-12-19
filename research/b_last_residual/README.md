# B E10 final-query localization bypass: independent CPU audit and proposed short trial

**Recommendation:** a frozen endpoint-only paired trial is worth one small run.
No detector fit, GPU inference, H600 scoring, queue event or production ran for
this audit. CPU admission tests do not constitute formal training admission.

## Evidence and limits

The already sealed B E10 GPU report uses **600 images and 36,032 distinct
within-image query IDs** from the original Top100. On those fixed IDs the
median absolute maximum of four original-image cx/cy/w/h coordinate updates
was **3.09985, 2.47747, 1.15590, .01167, .00549, .00123 px** across layers
1–6; late maxima were **.01522, .01873, .00389 px**. That is direct
FP32 reference-chain evidence, independently of BF16 output quantization.
Q32 coincides with the final native decoder reference in the earlier run
but corrects its separately quantized head readout. Native Q 47.8671% and
Q32 48.7443% are final readout AP scores, not per-layer scores. The
raw per-image NPZ and E10 tensors were not in the Mac handoff. Do not
mistake movement measurements for AP or exact layerwise matching counts.

On three previously saved genuine-image tensors (900 E10 hidden rows),
the second ReLU was zero on all rows of layers 4–6, with either the
official-weight or E10 regression MLP. The preceding layer had 900/900
active rows. This identifies a gate on sampled inputs, not every train or
test input and not the official checkpoint's activations on its own domain.
In a new CPU fixture of the authentic SHA-verified official last MLP,
202/300 **synthetic** hidden rows activate that ReLU: it is not
unconditionally dead. A separate zero-ReLU fixture shows all three weight
matrices and the first two biases get exactly zero loss gradient; the
final bias remains live, and a zero-start linear bypass gets a nonzero
gradient immediately. These gradients are fixtures, not historical training
measurements. A dead input produces a box-logit residual equal to the final bias.

The original B source strictly inherited like-shaped regression matrices
and put them in inherited-detector AdamW (peak 2.5e-5, WD .05, bias no decay).
The 7,000-step 350 warmup then cosine schedule gives WD-only multiplier
**0.99521708505**, or **0.478291%** relative L2 movement. Endpoint ratios:

| Decoder layer | Linear1 | Linear2 | Linear3 |
|---|---:|---:|---:|
| 4 | 1.83972% | .69454% | 5.78235% |
| 5 | .47811% | .47817% | .47806% |
| 6 | .67123% | .61136% | 4.28440% |

Layer 5 is compatible with pure weight decay; scalar norms cannot prove
direction or historical gradients. Layers 4 and 6 exceed WD-only under
the verified inheritance and schedule. That does not identify which
iterations or whether matching, denoising or auxiliary embeddings caused
the difference. Original final/auxiliary/denoising L1/GIoU paths exist.
The reference passed to the next attention layer is detached, and IoU
as a QFL target is detached, but the attached per-layer regression outputs
are still supervised. No missing regression loss was demonstrated.

## Fixed prospective paired trial (requires separate approval)

- Frozen exact B E10 native endpoint 8d6cbb8e…, official Train1400 only
  for supervision; existing B preprocessing at 1024² RGB area. H600 only
  after both fits and prediction models are sealed; H145 reported
  separately. No Test1000, main, long-train checkpoints or switching OS.
- **REF** exact frozen Q32; **RES** 1,028-parameter hidden-to-box
  zero-start linear correction (center shift in current box-size units,
  log size); **MLP** train a clone of native sixth-layer regression
  branch using its original additive box logits. Subtract frozen MLP's
  FP32 output in the control before adding to original Q32 logits so all
  three start exactly at Q32 and don't conflate initial MLP rounding.
  Both native classifier and internal decoder/reference paths remain read-only.
- B's no-gradient forward is shared. One native Hungarian match on the
  same frozen Q32 and logits, identical targets for the two active arms.
  The exact installed head's L1 and GIoU loss modules consume real positive
  targets with native weights and normalization. Never pass labels or
  assignment status into readout. Report loss, real gradients, success of
  optimizer update, original MLP bias/weight activity and actual AP.
- Two Train1400 epochs, 1,400 updates per arm, 2,800 shared forward images,
  microbatch1, accumulate2, original seed46 image ordering and horizontal
  augmentation, fresh AdamW LR 1e-4, WD0, independent per-arm clip1. No
  best checkpoint, sweeps or dyn schedule. First40 real microbatches
  are part of training, not a separate run. No GPU request until approval.
- Same native final query IDs/classes/scores/order; only new box geometry
  changes. H600 one 600-image forward for all arms, exact E05 mAP50–95 and
  AP50/75/90/95, scene intervals, repaired/damaged matches. Reuse mature
  P2/P13 S0 fixed B-slot replay, not a new source stream, and historical
  original anchor; no SAM or production. To attribute gains to the bypass
  it must beat both frozen Q32 and MLP; allocate production follow-up by
  actual paired pool AP, not proxy loss or AP95 alone. No automatic promotion.
- Prior joint end-to-end inference 159.364 s/600 images (included ATSS/RoI),
  peak reserved 1.20 GiB, host 4.3 GiB. 3,400 shared images at .266s is
  about 15.1 GPU minutes before fit, decode and I/O overhead. Proposed hard
  limits **GPU 25 min, service wall 45 min, CPU 35 core-min, host RAM 8
  GiB, CUDA reserved 4.5 GiB, new disk .50 GiB, zero swap**. This is an
  estimate, not trained throughput; first40 actual forecast and driver
  telemetry must support the hard budgets. Abort instead of shrinking
  the dose or reallocating LR. Do not duplicate the full endpoint weights.

Code: residual.py (real head capture/targets/loss/shared training and
native readout), test_residual.py / cpu_fixture.json (CPU checks with
synthetic inputs, including actual official terminal MLP weights).
Primary source: [Co-DETR native head](https://github.com/Sense-X/Co-DETR/blob/26653521e47157fdd819e764b4bb949057ea9f3b/projects/models/co_dino_head.py)
and [decoder](https://github.com/Sense-X/Co-DETR/blob/26653521e47157fdd819e764b4bb949057ea9f3b/projects/models/transformer.py).
No images, predictions, weight tensors or matching labels in this archive.

The proposed native systemd payload is fit_b.py. It requires a future
owner permit, original GPU lease and explicit resource deadline; without
these it cannot import the detector or create a run. Before activation
verify real service stage accounting/drain and the recorded SHA-pinned
runtime on TX; CPU scoring runs off the sealed predictions only. The
assets are not queued, and real TX activation/throughput stays unverified.
