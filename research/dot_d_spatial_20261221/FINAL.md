# Spatial D formal result: stride-4 detail vs low-pass / ordinary E12

Frozen `adb5ecc7` protocol and `a4923d648` entry. D-T uses the true stride-4 stem at the last H2 decoder layer, D-S the same branch on the low-pass stride-8 control. Under the same E10 starting state, exactly 1,400 successful updates per arm, fixed true batch 2 and seed/sampler/LR/AdamW semantics. O is the previous ordinary E12 checkpoint and H600 native bank, not a retrain or re-export. No new fusion, GPU re-evaluation, Test1000 or change to #250.

## Primary results

Metric: mAP50–95, %. Mature pools are the same frozen A with H2×4 in its original slot.

| Score | E10 | O (E12) | S (E12) | T (E12) | T−O pp | T−S pp |
|---|---:|---:|---:|---:|---:|---:|
| Single model | 55.23634 | 55.11088 | 54.90086 | 54.86989 | −0.24098 | −0.03097 |
| P2E2 | 60.66397 | 60.63419 | 60.59333 | **60.74898** | **+0.11479** | **+0.15565** |
| P13E2 | **60.70782** | 60.66122 | 60.61067 | 60.62550 | **−0.03572** | **+0.01483** |

T−O on 145 new images: **+0.19240 / +0.07837 pp** (P2E2 / P13E2). Relative to E10 the new-image deltas are **−0.09491 / +0.02069 pp**. Excluding cars from the macro mean, T−O remains **+0.13301 / −0.02485 pp**; T−S is **+0.16951 / +0.01955 pp**. Boats are positive in both T−S pool comparisons, but by themselves account for more than the tiny P13E2 overall T−S benefit. T−O class changes include tricycle +0.755 and boat +0.274 pp in P2E2, boat +0.207 and UAV −0.335 pp in P13E2. The report does not infer improvement for every class, scene, or single model.

| Actual evaluator winners | IoU .85: new/lost | IoU .90: new/lost |
|---|---:|---:|
| P2E2 T−O | 19/12 | 8/9 |
| P13E2 T−O | 14/20 | 4/8 |
| Same GT in both pools, T−O | 8/8 | 1/3 |
| P2E2 T−S | 16/15 | 8/10 |
| P13E2 T−S | 16/16 | 10/8 |
| Same GT in both pools, T−S | 9/6 | 2/3 |

Small GT (1,365 total, area <32² at 1,024 long side): T−O at .85 **10/7 and 6/14**; at .90 **3/4 and 2/5**. These are actual assignment changes, not a separate small-object AP or an oracle ceiling. Example of scene spread: T−O .85 gains appeared across 18 P2E2 / 13 P13E2 scenes, losses across 10 / 17 scenes. Full ten-IoU, per-class, 145-new-image, same-GT and subgroup aggregates are linked below.

**Decision:** the real finer feature beats low-pass in both frozen pools, but the smaller result is fragile and the method does not consistently beat ordinary E12 or the original E10. Keep the mechanism/assets and stop this short screen; no deployment, longer training, or production package based on these results.

## Execution proof

Physical order on TX (Beijing time, Dec 21): **#331 D-T 22:53:11–23:11:55 → #333 Q-T E11 export 23:11:57–23:17:11 → #334 Q-S E11 export 23:17:12–23:22:23 → #332 D-S 23:22:24–23:41:11**. Both Q receipts produced the registered safe automatic D-S release. No interruption or duplicate admission.

Both D runs sealed and independently reloaded 7032, E11/7700 and E12/8400; next real CUDA updates matched restorable sampler/RNG receipts. Both 600-image blind banks have 1,200 verified detail-EMA hook calls each. GPU reservation peaks **5.625 / 5.744 GiB** (T/S); actual update-loop sums **777.1 / 779.4 s** and full blind exports **314.3 / 310.7 s**. CPU sidecar finished 23:53:35 (total measured CPU 738.5 s, scored assets plus subgroup report). No raw boxes, labels, model parameters, or images are in these GitHub aggregates.

- [Official aggregate](final-aggregate/scores.json), SHA256 `04fe590b49f5cc97a616c862c8af5eb36025d8e3c4ade759b07f47fd2b3f5a68`
- [Small and non-car](final-aggregate/subgroups.json), SHA256 `37b8d3a4c02352a0a72fef64a0fb27f8973bb77eb174b5b7e238fa482fe90b02`
- [Independent checkpoints and real GPU path](final-aggregate/gpu.json)
- [R5 execution order and safe releases](final-aggregate/r5_order.json)
