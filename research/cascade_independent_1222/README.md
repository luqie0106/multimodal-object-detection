# Revisiting a native Cascade's conditional geometry
Not CAS-R (a regressor on an existing WBF seat) or a new training attempt. Archived R18 Cascade R-CNN R50 E26 runs its **own** RPN, remeasures its own successive RoIs and predicts native classes and boxes. We check what survives relative to the modern pool, not the old V10 ensemble. No production data.

**First, identity.** The original held-out H600 native rows SHA `a76a587e4835723a5b49b527ba65d09e676bdbe2cb70a29da2fcf007d2724485` and E26 checkpoint `7249e831df7f7ec6f7bed714cf7e3be0abae96d317967616ee4526255780147f` matched the training/evaluation receipt. Reconstructed the historical claim of 110 @.75 GT identities C26 covered while V10 failed. Only **one** of those 110 is still missing a .75 box of any class in modern A. Across 4,028 H600 GT, native C26 top100 one-to-one correct-class TP on objects lacking *any* modern native geometry are 0/1/6/14/9 at .50/.75/.85/.90/.95, on 0/1/6/13/7 scenes. Thus evidence is strict localization, *not* broad new-object recall. These are not mature-pool gained TP. Both P2E2 and P13E2 raw-stream ledgers agree.

**Frozen CPU counterfactual.** A scene-hashed 24-image Train1400 sample (201 GT, in-sample) used the original mmdetection runtime/weights, full 1920×1024 bounded native transform, 1,000 RPN proposals and the original class/box heads and class NMS .5. T = official all-three-stage Cascade. S samples stages 2/3 at each proposal's **initial** RoI, keeping the decoder's true evolving reference boxes, matching proposal count, heads, averaging and final NMS. F = unmodified first-stage predictions. Full image and proposal stage 1 were computed once per image, CUDA hidden; candidates were sealed before evaluation. On an extra archived H600 image T produced exactly 128 rows (original GPU: 128); first 100 old rows had a same-class normalized box within .001, median best box error .000013, maximum .000204. This is numerical parity on one image, not a full H600 CPU reproduction.

| Frozen readout | Official 12-class mAP50–95 on Train24 |
|---|---:|
| F: one stage | 58.54690% |
| S: three stages, stale measurement regions | 36.32738% |
| T: original three-stage resampling | 62.66759% |

T−F matched TP gains/losses @.85/.90/.95 = **11/7, 21/5, 27/10**. The large T−S difference is an inference counterfactual: stale features are out of the model's training distribution, not an independently trained equal-dose competitor. Do not extrapolate this difference to change in mature mAP. All predictions, restoration evidence and the failed initial transfer attempt are preserved on the research NVMe. The aggregate `evidence/stage_result.json` includes eval per class and all ten thresholds.

To reproduce: from MMD project root, `fusion/bin/python`, empty CUDA, low-priority single CPU: `audit_native.py` (sealed H600 cache), `stage_probe.py` (24 Train images + 1 held-out parity), `score_stage.py`. `replay.py` is a separate queued CPU replay of unchanged H600 T at fixed ×2 against 27-stream A and the independently sealed empty slot; no re-inference or parameter sweep. Final mature deltas must come from its receipt. No GPU or Test1000 request for these steps.
