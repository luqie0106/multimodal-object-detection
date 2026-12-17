# Hybrid-QF Stage B: supervised queries over actual ECDet memory

**Status: CPU engineering PASS.** No newly allocated GPU, no H600 inference or scoring, no Test1000, no queue edit, no claim of AP improvement. This branch is Stage B only, based on the original QF commit `c9580318a7c992a688f78dc67ebb485a4a38ceba` and follows the initial audit `0947bd1bfbd41e7be2562ddb59f754517e293bb3`.

## Real implementation

- `stage_b.py` reuses the pinned deployed QF Dense1400 Final50 native loader, source and EMA, RGB 1024 preprocessing and decoder pre-hook. It forwards the original detector in eval/no-grad. It adds a **parallel** external branch that samples the actual pyramid memory, adapts source-tagged WBF or native proposals, and runs one actual frozen ECDet deformable decoder layer against that same memory. It trains a small query adapter and box/class residual heads (38,966 parameters). It never replaces the original detector, WBF list, or raw D/E/R candidate branch. The explicit off-switch calls the original detector with no hook or side decoder and returns raw candidates without change.
- Official C-3R B700 labels, restricted to the existing 243-image NRF training bank after its scene exclusion. The E/R/D source models fitted A700 only. A candidate is either one of up to 64 three-family WBF75 candidates (`2:4:4`) or one of up to 64 native geometry references, round-robin across NMS70/Top100 source streams, with actual family, native query and source-row identity. This is the **three-source experimental guide**, not the current mature RealHS base. The separate Dense1400 memory parent is frozen and has seen these official training images during its own development; do not call its backbone cross-fitted. The guides and supervision are not H600 or Test1000.
- Hungarian focal-class/L1/GIoU cost `2:5:2` uses actual GT, never WBF pseudo-labels. Classification focal loss applies to all external rows and positives train an L1+GIoU localization residual. Emitted boxes obey image bounds. Matching/L1/GIoU/focal are computed from FP32 outputs, AdamW `3e-4`/WD `1e-4`, clip 1.0. The code uses an explicit disabled branch for exact baseline equivalence; learned residual heads have small nonzero init so the adapter gets a real first gradient.

## Real one-update report

One official B700 RGB frame on TX (not a synthetic fixture), 128 real queries (64+64), 3 GT matched, loss 3.62849, bottleneck gradient sum 0.0359954, adapter parameter change ΔL2-sum 0.122874. Dense ECDet is gradient-free; side branch on leaves native tensors exact, bypass off gives the identical tensors and 100 scored native rows; raw 300 rows untouched. CUDA invisible; exit 0; service wall 39.347 s, CPU 27.208 s, peak 1.5 GiB (no swap). See `stage_b_smoke.json`. We did not compare entire mature RealHS replay; this validates native bypass and a live GT update only. It is not convergence, competitive efficacy, or BF16 GPU admission evidence.

## Proposed bounded continuation (not yet authorized)

1. **Fixed** two passes over those 243 Dev images, 486 updates, batch 1, seed 20261218, BF16 native/decoder autocast with FP32 loss, only last adapter. No run extension or H600 schedule decisions. After counted step 20 check actual speed and peak reserved; stop rather than change dose if projected train + export cannot fit. Use the existing shared GPU lock, a persistent one-shot service and non-overwriting output directory; queued production stays ahead.
2. Export once over the 371 NRF scene-locked H600 evaluation images with `validate_b.py export`, using the inherited 3-source WBF/raw guidance; do not fit or tune on this split. `validate_b.py score` reports the same native .001/NMS70/Top100 scorer on **NATIVE** (evidence reference), **GUIDANCE** (WBF+raw refs and original proposal class/score), **GEOMETRY** (trained coordinates but same proposal class/score), and **JOINT** (trained geometry + class). This distinguishes actual added geometry value from reranking. Report AP50/75/90/95 + mAP50–95, and trace actual high-IoU crossings before authorizing any mature pool or production work. The held-out runner/scorer were syntax checked only; no new H600 assets were read.
3. Estimated GPU 5–10 min; proposal **hard 20 GPU min**, inclusive of counted admission, export and any failure. Estimate is provisional from original QF's 68.60 s GPU-lock runtime for 600 images / 3 arms (not measured adapter BF16 throughput). Proposed CPU ≤15 core-min, wall ≤25 min, RAM ≤6 GiB, no swap, VRAM reserved ≤4 GiB, disk <250 MiB. If the adapter cannot retain or improve coverage and actual AP over unadapted guidance, do not automatically combine with Stage A or generate production.

After approval, deploy these two scripts to a new isolated TX work directory `$J/src`, start in `~/projects/mmd`, and run the following under the budgeted persistent wrapper. The existing lock must already be open/held by the wrapper and inherited as `MMD_GPU_LOCK_FD`; no queue registration is performed by these scripts:

```bash
PY="$PWD/.r45-envs/ltdetr/bin/python"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
"$PY" -Bu "$J/src/stage_b.py" train --device cuda --steps 486 --out "$J/main"
"$PY" -Bu "$J/src/validate_b.py" export "$J/main/last.pt" "$J/candidates.json.gz" --device cuda
# Release the inherited GPU lock before CPU scoring.
CUDA_VISIBLE_DEVICES= "$PY" -Bu "$J/src/validate_b.py" score "$J/candidates.json.gz" "$J/report.json"
```

Integration remains separate: a positive held-out result must be tested as a verified plug-in on both frozen mature pools with proper fixed confidence semantics and a consistent comparison of underlying candidate identities. Do not equate the 371-image engineering track or standalone native decode with the production chain.


## Approval and actual serial registration

The owner subsequently approved A and B within the listed budgets. B was **queued, not started** on TX as `hybrid-qf-b-20261218a`: immediately behind `hybrid-qf-a-20261218a` and before the next preexisting Reg task. H2 remains in front of both. The then-running high-resolution ECDet task was not interrupted. The existing worker and shared lock were not altered.

`schedule_b.py` binds the actual source and six native candidate cache identities. The dedicated user systemd service caps GPU lock at 20 minutes for training and export together, uses a counted 20-update throughput check, releases the GPU before scoring, and enforces CPU/wall, memory/swap and allocator bounds. The CPU/engineering smoke source is unchanged. No formal GPU result, H600 AP, Stage C, production action, or Test1000 access has taken place at registration.

Actual spec, seal, and queue readback: `stage_b_spec.json`, `stage_b_formal_seal.json`, `stage_b_queued.json`. The artifact root on TX is `runs/research/hybrid-qf-stage-b-20261218a`; after execution its `complete.json`, `report.json` and separate stage logs are the sources of truth.
