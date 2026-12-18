# MTPD matched curricula: final H600 result

**Scientific verdict: STOP the tested multi-teacher curriculum as a promotion candidate.** Engineering recovery passed. C4→ECDet (CE) is very slightly ahead of its equal-step controls in the prespecified larger pool, but it loses to both native controls and does not lead in the smaller pool. This does not establish a transferable benefit from the teacher sequence. No new experiment, production conversion, or submission follows.

## Locked formal results

All AP values below are percentages. CE = C4→ECDet; EC = ECDet→C4; EE = ECDet→ECDet. Each uses the same student, seed, image order, total 1,400 accepted optimizer/EMA updates, and frozen endpoint. Native mAP applies original Top300→class NMS70→.001→Top100. The two frozen pools each replace only the RGB ×2 slot; they use the same H600, so they are not independent confirmations.

| Arm / reference | Native mAP50–95 | Native AP50 | Native AP75 | Native AP90 | Native AP95 | V36-dual22-addRGB2 mAP | +ECDet2 mAP (prespecified larger pool) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CE | 55.694356 | 81.751564 | 58.863659 | 27.021182 | 10.540883 | 60.470002 | 60.566084 |
| EC | 55.794220 | 81.812669 | 58.667824 | 26.981254 | 10.542247 | 60.471319 | 60.559688 |
| EE | 55.818816 | 81.731410 | 58.739105 | 27.187334 | 10.733369 | 60.470033 | 60.556838 |
| Original RGB Final60 (archived; no matched continuation) / each same-run mother | 55.972146 | 82.094614 | 58.585128 | 26.873776 | 10.610447 | 60.429821 | 60.539931 |

| Contrast, pp | Native | Smaller pool | Larger pool |
|---|---:|---:|---:|
| CE – EC | −0.099865 | −0.001317 | +0.006395 |
| CE – EE | −0.124460 | −0.000031 | +0.009246 |
| CE – original reference | −0.277791 | +0.040181 | +0.026152 |
| EC – original reference | −0.177926 | +0.041497 | +0.019757 |
| EE – original reference | −0.153331 | +0.040212 | +0.016906 |

The native archived Final60 is useful context, **not a 1,400-step no-KD arm**. The frozen three-arm design tests comparative curriculum order, not whether KD helps in general. The same-run pool mothers were recomputed once per recipe; both exactly reproduce *all* metric fields in the distinct Dec10 ordinary/KD Linux reference receipts, with the same frozen baseline prediction SHA. The new arm candidates were separately inferred and the six pools independently replayed on those arms. None of these pool rows is the full 61.7 production chain or a leaderboard result.

In the larger pool, CE's AP90/AP95 were **28.606968 / 9.803612**, versus EC **28.612199 / 9.803549**, EE **28.610247 / 9.811211**, and original mother **28.652891 / 9.839685**. This describes positioning risk, not an additional scientific veto. All ten thresholds and per-class AP for every cell are in [terminal-aggregate.json](terminal-aggregate.json). This stage does not publish per-target gain/loss counts or paired intervals; no new match/AP passes were opened to manufacture them.

## Causal and engineering scope

- The six existing first-32 effective-KD gates and all six completed-epoch coverage/gradient gates actually passed. Matched targets accepted for geometry in epochs 1/2 were **16.845/13.351% CE**, **14.044/15.661% EC**, **14.111/13.206% EE**. Thus the outcome is not “no teacher gradient.” The two-stage history also mixes sequence effects with recency of the teacher; there is no general inference against all curricula.
- EE truly resumed from the original sealed `91a1061799b22d4c36eaf16cdbf70acba4478d37420e63a883cc8042b6250ea7` at update/EMA/scheduler **700**. The real runtime verified model, EMA, optimizer, CPU and CUDA RNG exactly **before** resumed forwarding; epoch 2 completed **700 additional** updates, ending **1400/1400**. CE and EC original outputs were not retrained or rewritten. Exact checkpoint restoration is not a claim of bit-identical future CUDA backward.
- Locked H600 used for evaluation only. No new seed, criterion, teacher order, dose, H600 training or model selection. No Test1000 access, production or further compute.

## Terminal receipts

Queue **#132**, done, exit **0** (it moved from original append position #129 after higher-priority insertions). Service `mmd-mtpd-native-ee-20261218a.service`, systemd invocation `9a9251b5391945baa77ba4b7d8e563a8`, Beijing **12:08:27–12:41:12**. Complete states preserved on TX; no model or prediction bank published.

| Charged budget | Old #121 | Added at recovery, including charged prep | Total | Cap |
|---|---:|---:|---:|---:|
| GPU-lock/wrapper minutes | 33.253 | 15.242 | 48.495 | 60 |
| CPU core-minutes | 33.920 | 34.985 | 68.904 | 70 |
| Service wall minutes | 34.450 | 33.476 | 67.926 | 85 |
| Disk, bytes | 2,203,869,184 | 903,663,616 | 3,107,532,800 | 4,294,967,296 |

Dynamic host caps were **9.14 GiB RAM / 1 GiB swap**, not a fixed 10/4 allocation. systemd saw **5.8G RAM and 12.1M swap** peak, and the CPU cap retained **65.73 core-seconds**. GPU owner-stage exit zero throughout; native peak reserved was **618,659,840 bytes per export**. For the exact counters, source pairs, intact archive hashes and written files, see [terminal aggregate](terminal-aggregate.json) and [implementation and budget freeze](READINESS.md). The source of each aggregate is separately pinned in the JSON. Protected older files, `main`, and production assets were not changed.
