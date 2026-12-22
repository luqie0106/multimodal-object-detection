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

### Final H600: the native localization signal largely fails to convert
Reused all 600 existing T predictions; exactly the original class NMS .50 / .001 export, fixed ×2, 27 other streams unchanged. One new standalone source slot only. `verify_mature.py` independently reopened the final per-image rows; official 12-class scores and all ten per-target gain/loss counts matched the sealed arrays.

| Actual fixed ×2 outcome | P2E2 | P13E2 |
|---|---:|---:|
| mAP50–95 | 60.64160% | 60.64347% |
| Δ vs unchanged A | −0.02238 pp | −0.06435 pp |
| Δ vs matched empty ×2 slot | −0.05090 pp | −0.08332 pp |
| 145 new-scene images, Δ vs A | +0.07848 pp | −0.09135 pp |
| .85 TP gained/lost vs A | 24/20 | 31/22 |
| .90 TP gained/lost vs A | 18/26 | 10/26 |
| .95 TP gained/lost vs A | 19/12 | 15/16 |

Of the source's six @.85 native geometry opportunities truly absent from other streams, **one car** became a new TP in both pools. The 14 @.90 and nine @.95 such native opportunities converted to **zero** in either pool. The other table gains are mostly identity/position changes on already-covered objects, not new missing-box recoveries. Removing empty-slot effects leaves both overall deltas negative. Source’s native high-IoU geometry is real; this *fixed append* is not supported as a competition improvement. **Preserve E26 but close this route for this window; neither the proposed F/S GPU decomposition nor training or production is recommended.**

Pure CPU time 235.1 s, elapsed 441.9 s including waiting for the existing replay lock, peak RSS 2.37 GiB; zero inference or training. Initial attempt lacked the canonical required core affinity and stopped before scoring; completed retry used taskset core 6. Degenerate boxes were skipped by the unchanged historical WBF implementation, without changing the frozen bank. All score shards, warnings and original exits retained on NVMe. For reproducibility: [original Cascade R-CNN mechanism, §4](https://openaccess.thecvf.com/content_cvpr_2018/papers/Cai_Cascade_R-CNN_Delving_CVPR_2018_paper.pdf#page=4).
