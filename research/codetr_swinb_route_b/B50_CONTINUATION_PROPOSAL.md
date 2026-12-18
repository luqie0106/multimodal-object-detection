# Swin-B 10 → 50: continuation protocol for review only

**Not authorized to run; no queue action.** The live receipt showed #145
Swin-L running, #147 Swin-B still unstarted at stage 0, and no new true B
training steps or epoch-10 evaluation. The [fixed #147 deployment](B10_DUAL_QUEUE.md)
plans 10 epochs / 7,000 updates plus one terminal H600 forward. Its
`final-native.pth` is the complete inference state. Separately,
`final-resume.pth` is written once at the end **only** if final closure can
safely seal it; a normal native endpoint alone does not imply that the
recovery file exists. The old cycle stops after 7,000 by construction.

Upstream's original COCO 3× Swin-B config was **36 epochs, LR drop at 30**,
not a transferable guarantee about this small-domain adaptation. The
first 10 MMD epochs had their own complete warmup/cosine. A successful
continuation is therefore **10 + 40 with one documented LR transition**,
not “exactly the original first 10 epochs of a 50-epoch schedule.” No
claim that more epochs necessarily improve held-out AP.

## Entry gates: do not start from a bare PTH

1. #147 must have completed all 7,000, with `RESUME_STATE_SEALED`; pinned
   native model, resume, parent, code, original permit, Train1400 split,
   kernels, class/head identity, and actual old status/receipt all bind.
   Validate hashes, deserialization using `weights_only=True`, ranks,
   tensor dtypes and names, AdamW group order and moments, LR group rates,
   sampler/cursor, and exact frozen fingerprint against the reconstructed
   official parent, **before** requesting a GPU slot.
2. The continuation accepts absolute step **7,000** and next epoch **11,
   offset 0** only. Restore active parameters and full model buffers,
   inherited exact frozen parameters, actual AdamW moments/step, group
   scheduler policy (no PyTorch LR object exists), Python/NumPy/Torch CPU
   and CUDA RNG. Check the regenerated epoch-11 input order and flip
   digest before consumption. Restore RNG immediately before starting
   its normal epoch-boundary DataLoader iterator, so seeding is not
   consumed twice. No fresh seeding, Adam reset, EMA substitution,
   additional unfreeze or 10-epoch restart. Stage-3 checkpoint gradients
   remain genuine, old heads/loss/augmentation/batch/precision unchanged.
3. **Current status of code:** the compact serializer and CPU-tiny state
   restore fixture exist, and #147 is wired for final write only. No
   authorized production resume loop imports a prior state or extends the
   training clock; no real recovered GPU validation of exact continuation
   yet. A later independent extension must implement that entry. A small
   same-state restored-step smoke (if separately approved, cost included)
   verifies finite FP32 loss, update/state/time/class/shape contracts, but
   does not make SM120 atomic ops bitwise deterministic across restarts.
   If the prior artifact is absent, inconsistent or incomplete, stop and
   report. Do not try to reconstruct missing Adam state from inference
   weights, rerun the first 10, or circumvent scope.

## One explicit learning-rate continuation (proposed, freeze before H)

Original base group rates unchanged: new class-dependent tensors **1e−4**;
inherited detector **2.5e−5**; Swin final stage **1e−5**. The completed
10-epoch scheduler ends at **0.10 × base**. Verify that the actual
terminal AdamW group rates match it exactly; otherwise stop and examine.

Let (g) be the absolute index of the next update and (k=g-7000)
((0 le k le 27{,}999)). Keep AdamW and its state. The new multiplier
starts at exactly the old terminal value, ramps linearly **0.10 → 0.50**
over the first 700 updates, then cosine-decays to **0.10** at update
34,999:

```
k <= 700 : f = .10 + .40 * (k / 700)
otherwise : f = .10 + .20 * (1 + cos(pi * (k - 700) / (27999 - 700)))
lr[group] = original_base[group] * f
```

This is one deliberate smaller re-warm (no discontinuity, no return to
full base); solely continuing the old 0.10 floor is not the same
investment. No schedule sweep, no H600-informed dose changes, no training
and evaluation mixing, no automatic model or milestone selection.

## Required milestones and inspection

| Epoch exactly | Absolute completed updates | State artifact |
|---:|---:|---|
| 10 | 7,000 | Reuse #147's already-sealed inference PTH, compact complete restart state and H600 results. If explicitly required, assemble a **self-contained** epoch-10 CKPT on CPU from its bound frozen parent + compact restart state without another epoch, forward, or change to those original files. |
| 20 / 30 / 40 / 50 | 14,000 / 21,000 / 28,000 / 35,000 | One **complete self-contained** CKPT (all model+optimizer+LR/group/global clock, next epoch/offset, deterministic order/transform identity, RNG) **and** one independent tensor-only PTH per epoch, preserving the immutable original results. |

Pre-stage unique milestone directories, verify free disk and output bound,
write durable exclusive temporary files, fsync files and directory, verify
both SHAs and strict CPU recovery identities, then publish a single
milestone manifest by atomic rename. Neither a half-written pair nor an
old-name overwrite is valid. Keep all 10-step interval/counter evidence;
daily timeout, kill or missing file retains the last complete milestone
and failure witness, not an automatic resume. Running out of capacity
must not cause old checkpoints to be pruned or overwritten.

Each epoch: confirm 1,400 official input IDs exactly once / 700 updates;
log actual GPU/CPU/wall, host and GPU peak/swap, loss, data throughput,
fused dispatch/fallback, active gradients and frozen-stage invariants.
Use fresh rolling wall-step estimates at every epoch, monitor disk
reserve for **all** required pairs, retain ≤7.35 GiB reserved and ≥15%
wall/headroom versus fixed stage cap. A hard envelope failure stops on
the last safe checkpoint; no image size, data, epoch count, or other
scientific shortcut. Protect existing compute plans and ordinary
exclusive GPU/sidecar admission.

For each listed checkpoint, if separately approved, exactly **one**
forward pass over the **same locked H600 ordered 600 images** (no H600 in
training/admission/dose). Same forward saves unchanged native **Top100**
and optional physically separate FP32 **raw300 query×class** bank with
lineage on the fixed frame. Reuse already-sealed epoch-10 observations;
do not silently run it again. Use the same official 12-class mAP50–95,
AP50/75/90/95, all ten thresholds, per-class AP, visible H600 scene overlap
caveat, and compact exact artifact/resource receipts per epoch. H600 is
reused and some scenes overlap Train1400; track fixed cohort trends, not
five independent test sets. Extra exact C3 dual-pool CPU scoring at four
new milestones is **not** included in this proposal, and cannot influence
training continuation. No Test1000, production, or online guarantee.

## Budget: extrapolated from short B admission, not #147 runtime

[#144 10-update run](LAST_STAGE_TX_RESULT.md): eight measured updates
0.81250–0.84887 s and median **0.82768 s**, 2.416 images/s, reserve
3.854 GiB. #147 has **not** supplied actual full-epoch throughput.
For **28,000 additional** updates, bare extrapolation is **379–396 min
(386 min median)**. Adding 10 min fixed cost and 20% overhead gives
**467–487 min of training** (about **476 min** at the median). Plan
bounded engineering/validation within that cushion; four new H600
exports add ≤48 GPU min by hard cap, not by measured per-epoch export
time. Provisional credible envelope: about **8h35–8h55 including the
four export caps**, plus occupancy/CPU scoring/separate queue wait.
Update the forecast from #147 at real epoch throughput and use its
actual closure/host data before asking to start.

Proposed **hard** caps, not authorization:

| Stage | GPU lock | CPU | Service wall | RAM / CUDA reserved | New storage |
|---|---:|---:|---:|---|---|
| Continuation 40 epochs, same 1024 | 500 min | 550 core-min | 520 min | 9 GiB / 7.35 GiB | included below |
| Four H600 milestone exports+native scores only | 4 × 12 min | 4 × 20 core-min | 4 × 30 min | 8 GiB / 7.35 GiB export; score isolated CUDA-hidden | included below |
| Optional CPU self-contained epoch-10 assembly | 0 | 5 core-min | 10 min | 6 GiB host | one additional CKPT |
| Total conservative worst-case serial | **548 min** | **635 core-min** | **650 min**, excluding queue wait | nonconcurrent; no swap | **8 GiB new**, subject to fresh admission |

Storage detail: complete model about **0.504 GB** including buffers, AdamW
moments about **0.507 GB**. Four self-contained CKPT + separate PTH pairs
about **6.06 GB decimal**; optional standalone 10th CKPT about **1.01 GB
decimal** on top of already preserved #147 results. Four new native/raw
banks, manifests and logs are additional. New 8 GiB accommodates the
bounded normal case without deleting history, but check cgroup headroom,
tmp/atomic peak and approved remaining free disk, not just current /tmp.
At read-back TX reported about **77 GiB** available volume space; this is
not a resource reservation. Exact training timestep costs, best epoch/AP
and same-domain convergence remain unknown.
