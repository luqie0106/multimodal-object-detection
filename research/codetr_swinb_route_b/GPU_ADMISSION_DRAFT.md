# Route B GPU engineering receipt to request separately (not runnable/queued)

Route B is the official 4-scale Co-Deformable-DETR / Swin-B COCO 3×, not TX
five-scale Co-DINO / Swin-L. Preserve 300 decoder queries, native RPN/RoI/ATSS
training and the positive-coordinate auxiliary decoder losses. Native B starts
at stride 8; nominal ~21.8k encoder locations for 1024² input area rather
than ~87k on stride-4 5-level L. The count does **not** give a measured GPU
throughput or predict equivalent MMD AP. Keep same legal 12 categories,
Train1400 image identity, full image/normalization, frozen selection policy and
aspect-preserving 1024²-area ingress. No crop/scale sweep. H600/T1000 not touched.

## Release prerequisites

1. A's native `fused_msda.apply` SM120 reference agreement and CUDA backward
   correctness must pass its own separately authorized admission first. It
   must support actual 8 heads × 32, four levels plus native ordered offsets,
   and give finite/nonzero gradients in value, offsets and attention.
   Route B has strict PyTorch reference CPU validation; no unvalidated GPU
   fallback. Verify two native metadata creation sites return the kernel's
   exact layout, and 12-class frozen exact checkpoint transfer on TX.
2. Verify official checkpoint size and SHA after copying from the isolated Mac
   asset into a new TX research-scoped input or a pre-existing verified cache.
   Stage code/env on TX's Linux SSD with no active compute competing; no write
   to Windows filesystem. Use isolated Python packages and verified source
   revision with Torch 2.7.1+cu128, CUDA-visible only inside the future approved
   service. Independent structural verification is not GPU admission.
3. Separate owner approval under the existing persistent scheduler/GPU lock.
   Strict shared host PSI/paging checks, allow at most 1 GiB per-cgroup swap only
   if the shared host reserve passes (default zero otherwise), no activation
   spill, no live priority override, no unapproved concurrency.

## Suggested first GPU scope: frozen Swin-B only

**Proposed, not yet measured or authorized:** ≤6 GPU lock minutes, ≤9 CPU
core-minutes, ≤9 min service wall, ≤9 GiB host RAM, ≤7.35 GiB CUDA reserved,
≤1.2 GiB new disk including target weight and scratch, ≤1 GiB own swap, existing
GPU/host protections stricter where applicable. Request two actual optimizer
steps, each 2 BF16 B=1 native microbatches (exact same predetermined Train1400
data contract used for Swin-L admission). Torch AdamW FP32 master/moments,
frozen Swin-B under no-grad BF16 and no AMP cast cache, active complete neck,
encoder, decoder, RPN/RoI/ATSS and auxiliary query paths; FP32 loss/matching and
sampling accumulation. Compare native full resolution standard output and
finite gradients on all groups before accepting both updates; verify immutable
Swin hashes and stage flags. Seal timings by stage, allocated/reserved/paging
and finite outputs. Clear live GPU state and stop after receipt. No final
checkpoint, no export, no AP, no automatic subsequent job. Stop for a failed
operator/precision/identity/resource check. No fallback to old kernels, code
shrink or extra arm in this authorization.

For follow-up throughput, if both steps pass and lead time warrants it, submit
a separately bounded fixed 8–12-update timing window (post-warmup, same data
plan, no protocol adaptation) and estimate Train1400 GPU exposure using
measured update pace and a 20% safety margin. Ordinary first steps alone do
not certify a training investment.

## Last-stage unfreeze is a separately authorized option

Do not mix with the frozen probe. Reinitialize from the exact same official
parent and seed, not a learned frozen-probe state. Unfreeze only layer 3's two
native Swin blocks plus `norm3`; keep patch embedding and layers 0–2 frozen/eval.
Use real non-reentrant checkpoint recomputation with autocast and RNG state
preserved; no full-backbone gradient, no moving more layers, no inference change
of the native Swin structure. CPU engineering verifies gradients, committed
updates and two calls/block including replay; GPU full-size peak and runtime
remain unknown. Request only if the frozen path has ample headroom and measured
time warrants a separately costed probe. The original upstream model and the
CPU engineering assets never enter the production pool in this phase.
