# R7 OOF-HQA paired confirmation

## Question and frozen intervention

Does allocating spare, correctly localized query ownership to independently
hard training instances beat doing the same operation on matched coverable
instances from the same images? This is a pairwise warm-start causal
comparison, not an estimate versus unmodified same-dose continuation and not
a finished solution for shared misses below IoU .50.

The high-level inspiration is Nguyen et al., [Improving Object Detection by
Label Assignment Distillation (WACV 2022)](https://openaccess.thecvf.com/content/WACV2022/html/Nguyen_Improving_Object_Detection_by_Label_Assignment_Distillation_WACV_2022_paper.html).
We do not use their code/weights, fit/replay scores or copy their loss.
Historical F/R/D candidate banks trained on A700 only; their B700 support is
real scene-out-of-fit (not five-fold, not bidirectional). Verify original
scene/group/annotation IDs, no A↔B leakage, 10,389 total Train1400 official
boxes, 5,296 B boxes. Labels and all-source native package identities are
frozen by pair_bank.py. Native same-class pre-NMS score threshold .001.
Hard: no raw same-class candidate at .75 but at least one .50.
Placebo: at least one .75; paired exactly within B700 image, class, area
and neighbor-overlap bin. 222 marked image pairs, 126 scenes; not additional
training images, hard labels or less favorable crops. A700 remains unmarked
because reverse scene-out-of-fit evidence is absent. All old GT keep their
original weights and active loss. Uncovered .50: 199 GT/97 images/64 scenes,
archived only and not an HQA target.

On the ordinary final H2 matcher, reconsider only the marked GT with its
original GO-owned query pointing outside its own GT box. Prefer a real unused
query anchored inside that box, under exclusive one-to-one assignment.
Protected stock assignments and all active GT stay feasible; tie choices
use the deterministic underlying original Hungarian cost/order. Ordinary
final MAL/L1/GIoU/FGL recompute; old GO, class GT, other layers and DN retain
the original mapping, supervision and coefficients. No additional decoder
query, no loss/policy scans, no use of H600 for choosing anything.

## Dose, evidence and evaluation

Two independent same full ordinary H2-X E10 checkpoints (identical raw,
EMA, AdamW, data order/HFlip seeds, LR and RNG) and 700 true Train1400
optimizer updates per arm. Use original exact 1024 RGB native loop,
BF16 forwards/FP32 criterion, batch=2. Formal first32 are part of that dose.
Seal each E11 checkpoint only after independent CPU readback. Export only
the two legal views (original and hflip) in FP32 on locked H600 600 images,
Top300 each, using image-only manifest. Export cannot reuse training clocks,
schedulers or CPU official scoring. Preserve partial checkpoints and leave
native ownership safe on failure. No Test1000, production, family changes,
external data, extra forward or training without new approval.

Both mature 25-route pools preserve exact WBF/RealCredit/TransferExpanded/
NMS90/Top100, replacing only C3×4 with the respective paired checkpoint.
Compare macro-12 mAP50–95 HARD–PLACEBO, 600 scene bootstrap and 5 scene
folds, against unchanged E10 context and the exact old REF array. Extra
AP thresholds and structural outcomes, action/swap counts, changed box
coverage, train-overlap-vs-held-scene readouts are diagnostics, no extra veto.
Treat zero effective training interventions as no exposure, not a
scientific refutation. No SAM/Agree20/HS or claim for a different live LB.

## Checks completed before formal training

- Native H2 pinned matcher/criterion on actual Train1400 annotation and
  controlled logits: bit-identical original loss/gradients when no marks
  or no legal changes, changed MAL/geometry/FDR derivatives on a legal move,
  all 22 nonfinal losses unchanged. This is not an actual model forward.
- True one-image original/flip loader: official annotation ID and coordinate
  correspondence retained, row permutation rejected; it is not a train step.
- Canonical Fusion process-local previously approved ABI view, no labels.
  Full old 25-route REF and E10 C3×4 pipeline on each of 16 predeclared
  sentinel indices per pool: four cells all 16/16, including exact row order
  and binary category+geometry+score tuples. No actual AP or training.
  Compact receipt parity-receipt.json; full TX diagnostic log is not exported.

Budget incl. measured qualifications: exactly one formal pair, GPU hard
32 min, CPU 55 core-min, task active wall 55 min, main RAM 9 GiB,
CUDA reserved 6.5 GiB, disk 2.5 GiB, no swap. Forecast formal GPU 26–30 min
from actual old E10 training and two-view export throughput; true bounded
admission only. Original no-label CPU probe/recheck total wall <45 sec/
CPU <33 sec/peak <0.80 GiB; reserve from cumulative ledger, no reset.
Sole operator appends after native #238/#239, only after independent
signature; no shared scheduler edits.
