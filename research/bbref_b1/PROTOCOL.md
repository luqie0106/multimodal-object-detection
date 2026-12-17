# B1 | BBRefinement bounded MMD mechanism port (pre-result 2026-12-17)

Approved 2026-12-17: one A700→B700 development screen, GPU hard limit 30 minutes.
Unchanged evaluation: archived B700 W0 of three A-trained families, 700 images,
70,000 original seats. No H600 / Test1000. Do not refit or rescore confidence,
rerun a detector, SAM, NMS or seat selection. Fixed original classes, scores,
seat IDs and stable ties. Read original RGB pixels; decode all usable crops,
and retain original coordinates for degenerate crops or invalid predictions.
No recipe variations, no production, no endpoint or subset selection on B700.

The paper's core mechanism is independently predicting four edges from a
240×240 original RGB crop, class + normalized center→256→1280 ReLU, elementwise
product with pooled EfficientNet-B1, then four sigmoid xyxy, trained by 1−IoU
with Adadelta lr1.0. Preserve symmetric inference padding (author archive
10% on each edge), cubic resize, and upper-left letterbox. A700 official boxes
only, draw one eligible (both sides ≥10 pixels, author minimum) box per image
each round; independently random per-side 0–20% integer paddings, center jitter
±10/240, author flip/HSV/CLAHE. No synthetic dummy training boxes if no eligible
GT. Batch30 drop-last (fresh deterministic shuffle per epoch), 70 fixed
epochs, seed 20261217, final only, no B700-driven scheduler or selection.

Compatibility-only PyTorch migration, not a bitwise reproduction: use existing
TX Torch/CUDA/OpenCV, upstream timm 1.0.22 B1 Noisy Student conversion and its
weight-matched RGB normalization consistently, explicit FP32 loss, BF16 autocast,
continuous inverse coordinates (no integer truncation), sane finite/nondegenerate
updates, clipping to image bounds. No COCO refiner head weights, external
training images, alternate backbone, or runtime rebuild. Only upstream generic
public initialization, SHA256 99dd0c41987381eed7d4082c55deda714e85a44ca7f1d244a30627b17d18768c.

Count first 20 actual training updates and five A-only images' inference-timing
crops within the formal budget; continue this same run if budget projection
(120% of remaining training + inference + checkpoint) and actual behavior fit.
GPU locked ≤1800 s, reserved ≤6.5 GiB; wall ≤2700 s, CPU ≤4500 core-s,
RAM ≤8 GiB, output ≤1 GiB and no swap. No subset reduction if out of budget.
Run through the existing FIFO and lock; score on CPU after releasing the GPU
lock. No automated reruns. Preserve GPU result and checkpoint if scoring fails.

Today's pre-result stop rule (not a numerical criterion from the prior report):
B1 minus original W0 full macro mAP50–95 ≥ +0.10 percentage points, lower bound
of paired 95% scene resampling interval >0, and ≥4/5 fixed scene-fold differences
>0. All three necessary. Report all ten APs, .90/.95 exact matched-GT rescues,
damages and reassignments (risk reporting, not arbitrary standalone veto).
Reuse R27 formal E05/retained R28 W0 ledger. Positive is B700 development evidence
and permits proposing a separate mature route, not independent confirmation.
Technical/runtime failure is ENGINEERING_STOP, not a null or negative AP result.

Sources: original MIT BBRefinement training notebook and v4.3 authors' B1
archive, timm upstream tf_efficientnet_b1.ns_jft_in1k, R20 A/B split, R24-A
sealed B700 W0 parents and R27/R28 unchanged E05/scene scoring.
