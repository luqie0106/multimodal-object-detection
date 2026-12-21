# W — H2-X small-object training-only spatial density pairing

Preparation only. Reuses the exact W transform and optimizer path from adb5ecc7. W is the original image-side monotone transform, not the D branch or Q replay. Nothing here enrolls or starts an R5 job. See the [original frozen contract](../spatial_1221/CONTRACT.md).

## Frozen deployment

TX source, checkpoints, CPU canaries, logs, H600 exports and scores belong entirely to the private W-spatial-20261221 subdirectory of the validated Windows NVMe bind. Read-only inputs remain their existing locations; no download, Samsung/root/HDD research write or modification to other runs. Use the canonical existing Fusion Python.

- W-T concentrates density over actual post-flip small-object centers (1024×576 effective area below 32²). W-S rolls only the same density distribution by half a 1024-grid cycle. Treatment is deterministic by image ID and absolute epoch, on exactly one of each consecutive two eligible epochs. Inactive pixels and GT are unchanged. Image, label and schedule transforms are the exact upstream code; every box edge is transformed forward, pixels sampled inversely with align_corners=False. No extra learned state.
- Formal stages are E10→E11→E12 then native H600. Both arms start at immutable E10 with the existing 543 AdamW entries, augmentation seed, six LR groups, 1024², real batch2 and original absolute schedule. Success steps only; BF16 forward and original FP32 loss and .1 gradient clip. All candidate work is stage-separated. Save complete pending state, then a GPU-hidden independent reader loads model and optimizer/LR, restores CPU RNG and confirms cursor before atomic publication. Failure preserves pending and prior accepted epochs. Private CPU canaries are never eligible for GPU checkpoints.
- The GPU path is closed without fresh owner-approved spec, actual R5 live task lease/pid/token, and original real exclusive lock. Drafts deliberately say authorized=false. Only after a future owner authorization, render the existing draft with the authority fields changed, place it as approved-W-T.json or approved-W-S.json alongside the unchanged draft, and use existing operator R5 tooling. This source does not write queue state, acquire a GPU for tests, or enroll a service. Epoch boundary pause, lock and stage receipts retain original semantics. The existing R5 `after` links require D-T/D-S (and W-T before W-S) to reach a terminal state only; they do not require their success or any output asset.
- Export reads verified E12 EMA and exact stock FP32 Native id/hflip, up to300 rows per view. Read only pinned Train1400/H600 RGB filename manifests before export; not COCO validation annotation JSON. No GT argument accepted by native file path, no geometry warp hook in eval. Verified chunks bind endpoint and order; reuse only matching pending chunks and preserve sealed banks. CPU scoring opens labels after both native and local fusion candidate seals and actual release proof.
- Independent scorer uses frozen A 27 routes, old H2×4 same-slot replacement, P2E2/P13E2 42.5/46.5 weights and real E05 12-class metrics. Reuse O and E10 frozen score arrays and raw endpoints, no GPU re-export. Report same-slot and standalone results separately, 145 novel/455 shared views, size and actual original-sensor resolution, per-class and per-IoU gains/losses, and correspondence to the original 27 input streams' strict all-class geometry gaps. Never reinterpret as #250. Frozen numerical package ABI only in per-process private allowlisted link view, no dependencies installed or interpreter changed. Frozen scorer requires CPU6; avoid running it on top of Q scoring. It never blocks the GPU queue.

## Actual CPU proof

The real training geometric audit and one Train1400 image native equivalence are in evidence/. Audit verifies 8 transformed image/arm exposures (two flips), unchanged labels/count/identity, exact identity for inactive images, reversible coordinate mapping, and real inverse bilinear pixel agreement. Both W and original E10 EMA id and hflip on the genuine training image return exactly the same 300 ordered rows per view, no H600 inference. Test1000 was never accessed.

## Realized Train1400 geometry dose (read only)

The frozen sampler produced 2,800 image exposures. Exactly 795 images qualified and were warped once per arm, of which 410 were actually flipped. Their 3,840 original small boxes had median area multiplier **2.432× in W-T, 0.691× in W-S** (enlarged 3,840 vs 303). The 4,528 other boxes in the same views changed by 1.256× versus 0.776× at the median. The density-shift control therefore controls for image transform construction and the exposure schedule, but **not** for true small-object scale: a T-vs-S win alone could simply reflect degradation of S, so the ordinary O anchor is necessary. These are geometric doses, not detection outcomes or evidence about H600; no H600 file/label read.

## CPU canary sequence

Run one process at a time and prefer production/Q/D when actual resources are tight. W arm artifacts isolate all logs and outputs. From canonical checkout, with CUDA hidden:

```sh
cd ~/projects/mmd
W="$HOME/.local/share/mmd-q-ssd-20261221/W-spatial-20261221/source"
PY="$HOME/miniconda3/envs/fusion/bin/python"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
nice -n 19 ionice -c 3 "$PY" -Bu "$W/w_cpu_proof.py" geometry
nice -n 19 ionice -c 3 "$PY" -Bu "$W/w_cpu_proof.py" native
# Share one mechanically identical inactive first batch only.
nice -n 19 ionice -c 3 "$PY" -Bu "$W/w_cpu_proof.py" update common 7000
nice -n 19 ionice -c 3 "$PY" -Bu "$W/w_cpu_proof.py" readback common
# Each arm executes a real W update to 7002, then reads back its own
# treatment checkpoint independently and carries out the next update.
for A in W-T W-S; do
  nice -n 19 ionice -c 3 "$PY" -Bu "$W/w_cpu_proof.py" update "$A" 7001
  nice -n 19 ionice -c 3 "$PY" -Bu "$W/w_cpu_proof.py" readback "$A"
  nice -n 19 ionice -c 3 "$PY" -Bu "$W/w_cpu_proof.py" update "$A" 7002
done
# Frozen A real result parity test without H600-label access.
taskset -c 6 nice -n 19 ionice -c 3 "$PY" -Bu "$W/w_score.py" smoke
```

CPU canaries preserve original CUDA RNG as uninterpreted bytes and validate CPU RNG/FP32 only. Future official GPU first 32 updates and observed VRAM/throughput are not claimed verified. The original 40–50 GPU minutes for two arms (roughly 6 GiB persistent inputs/output) are planning estimates, not runtime hard limits. The Git branch includes only code, contract and filtered scalar evidence, never checkpoint bytes, images, labels, raw candidates or private sampler cursor identities.
