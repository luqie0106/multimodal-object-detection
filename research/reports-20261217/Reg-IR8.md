# Reg-IR8 | frozen CPU preparation, no compute admission yet

## Question and controls

Does letting **pretrained RGB register tokens** read another sensor inside a
frozen trunk preserve useful new detection evidence after mature fusion?
[RegisterBridgeMM Tables V–VI](https://arxiv.org/html/2608.04833v1) motivate the
control, not a predicted gain. This is not a reproduction of its deeper,
bidirectional DINOv3-B architecture. RPSB drops registers at extraction;
CMGA-R modifies a 12×12 feature grid after the RGB trunk. Neither tests this
injection mechanism. The small four-register bandwidth can lose local detail.

- **Mother:** C3 DEIMv2-X RGB Train1400 Final100 EMA
  `cb8e887c7579c86ac440701591efd98abe182de867f286fae692eb06d43841be`, original
  fixed Final100, no H600 selection of the endpoint, A700+A/B protocol's
  original 1,400 manifest (official data only).
- **Code:** DEIMv2 archive SHA
  `cb9ad7c72b25ab22388c30631ded5a2ffaf54e897bdd421777d3a482923e5a9e`
  (`f005f50ce565e63f6c298feccb51901a98c3d035`), existing RPSB dataset/staged
  source from `0e16be893a39e59b4a41058b28a86b55e4025fe2`.
- Both modalities use the same fitted, frozen native RGB DINOv3-S+ weights.
  Input shape 1024², patch 16, 4,096 patch tokens, 384 channels.
  At zero-based block index 8, Q/K/V project to 96; softmax and value reduction are
  FP32. The 4 resulting outputs update only the four original RGB registers,
  with zero initial out projection. RGB patch, CLS, RoPE, STA, decoder, class
  outputs and native NMS/Top300 semantics stay unchanged. Block 11's native
  patch tap is the first readout that can reflect the update; do not add another tap.
- **I**: read matching IR patches using RGB registers as queries.
- **R**: read own RGB patches using RGB registers; preserves the same trainable
  weights and bridge and isolates sensory information. Reuse the same native RGB
  patch tensor instead of doing a duplicate identical frozen pass.
- **P**: read the same IR patches using 4 ordinary RGB patches at grid
  indices (16,16), (16,48), (48,16), (48,48), row-major, but write to the
  same RGB registers in the same order. This isolates register **queries**,
  not whether register destinations are useful.
- No added source vote or filtering, and no choice among layers, ranks or arms
  after seeing H600. Cold donor stream terminates at block 8 without autograd.

## Formal execution, pending explicit budget authorization

1. Reuse `research/rpsb_train.py:build_data` source staging, RGB/IR decoding,
   synchronized transforms, fixed C3 corner slots, boxes/labels/area hashing,
   and Train1400 membership/validation-overlap audit. Inference preprocessing
   is RPSB C3 native direct-square 1024, ImageNet normalization, FP32 batch 1.
2. I, R, P in that order, each 2 epochs × 700 updates, data policy epochs 92, 93,
   using the same deterministic RPSB slot/worker RNG, bridge seed 20261216,
   BF16 batch 2 and matched native DN, FP32 criterion. Only bridge grads,
   AdamW weight decay .0001, gradient clipping .1, warmup 200 steps to .0002
   then cosine to .000002, EMA .999 warmups 200. No arm sees validation
   outcomes until all three are sealed. No tuning, no resume rule inferred.
3. In the same run, charge first 20 updates to the budget; check zero-residual
   logits/boxes equal in FP32 and BF16 before training, initially blocked Q/K/V
   and later finite gradients, unchanged mother's state and non-zero final RGB
   patch perturbation. Time eight native FP32 postprocessed forwards on a train
   image, and project from measured steps and conservative historic export floor.
   Stop on resource or contract failure without changing precision, branches or
   training dose. This is not a second smoke run or a separate scientific arm.
4. Export fixed EMA once per arm on the signed H600 set after all arms trained.
   Reuse C3 postprocessor (native 300, no initial NMS, then archived .70 for
   mature bank). H600 is a locked maturity check, not an independent new label
   set and not for model/threshold selection. No Test1000, production, or training
   dataset externally sourced.
5. Compare to the unchanged reference in P13E2 (primary) and P2E2 (transfer
   reference) by replacing only C3, not XFinal, RF, or ECDet. Reuse the pinned
   mature WBF + frozen true out-of-fold RealCredit + NMS90/Top100 replay from
   `651683820ad9731f7f45d630dc4c5c7c70d4def4` and require original C3 bank/REF
   rows exact before candidate results. Report single and pool overall mAP50–95,
   paired differences and uncertainty I−{REF,R,P}, folds, ten bins, classes and
   original-hit damage. Both pools use the same H600. I must improve overall
   original P13E2 before proposing migration. Do not claim independent IR or
   register evidence if the respective I−R/P sign is not positive. No SAM
   replay in this test. No promotion or added experiments without approval.

## Costs / handoff

Requested cumulative caps: GPU 60 min, CPU 100 core-min, service wall 90 min,
RAM 9 GiB, CUDA reserved 6.6 GiB, disk 2 GiB. These are **proposals**, not
measured Reg-IR8 costs. Matched RPSB 1024 batch2 historical updates
were 0.520–0.550 s (4,200 × rate → 36.4–38.5 min). Past RPSB's 600-image,
4-mode FP32 export took 931 s in total (0.388 s/image-mode, includes loading and
staging; not the same model). New 1,800 image-mode exports estimate ≈11.6 min
from that floor. The estimated 48–51 min before extra overhead leaves a small
margin. The same earlier 6,054 MiB reserved is encouraging, not a Reg-IR8
proof: frozen earlier blocks and no-grad IR are cheap in activation terms,
but real GPU measurements alone decide. Use the original exclusive-GPU
FIFO and systemd resource wrapper **after authorization** with cumulative
usage deducted for each command; cap enforcement outside the Python loop
includes subprocesses, systemd deadline and cumulative wall/CPU across arms,
RAM/swap and disk. No new scheduler or changes to Dense1400.

Entry commands are intentionally not executable merely by import:
`python -m research.reg_ir8.run --help` and
`python -m research.reg_ir8.score_h600 --help`. Do not pass their
explicit execution flag until the experiment and resources are approved.
Future launch order: train I/R/P → frozen export I/R/P → CPU scoring.
For the score use a verified copy of
`research/mature_replay/joint/core.py` from `6516838` with its original scoring
environment/affinity and signed source caches, plus original C3 H600 raw rows
with SHA `168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc`.
If the original bank differs, leave the sealed outputs and report, no
substitutions from a nearby endpoint.

## CPU preparation evidence

Mac synthetic smoke used the exact archived DINOv3 trunk source on random
batch-2 64² inputs, not trained weights or real data; downstream model is a
synthetic reader of native tap outputs. In this test only, Q/V=1 and K=0 fill
upstream bias-mask NaN sentinels normally set by checkpoint loading. No
production code or weights edited. FP32/BF16 zero exact, no foreign gradients,
correct I/P vs R sensitivity, unchanged pre-hook/same-block patches, changed
block-11 patches after nonzero bridge, and all bridge gradients verified.
**Not tested in this turn:** actual C3 checkpoint/config and path availability
on TX, CUDA memory and full training/criterion, H600 export, or mature score.
No dataset images or predictions read, no GPU, TX or queue operations.
