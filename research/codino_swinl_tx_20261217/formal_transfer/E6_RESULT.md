# Co-DINO Swin-L Train1400: locked epoch-6 result and checkpoint receipt

Independent analysis of the existing #145 receipts, 2026-12-18 Beijing time.
Read-only inspection on TX. No additional forward, matching/metric replay,
training, scheduling changes, Test1000 access, or production action. The new
checkpoint protection receipt and CPU verifier were previously authorized,
separate from #145, and recorded below.

| Distinct state | Actual result |
|---|---|
| Training | **Complete, 6 epochs and 4,200 successful updates**. Original training systemd terminal exit 0; frozen backbone, all approved heads, no fallback or shortened dose reported. |
| Resume source | **PASS_ACTUAL_E6_CPU_MMAP** at 17:38. Stable original inode protected and actually loaded with Torch weights-only CPU mmap. Not a real GPU resume test. |
| H600 | Locked 600-image export and native 12-class scoring complete. **NATIVE_SCORED_MATURE_BLOCKED**. No measured P2E2 or P13E2 replacement AP/interval. |
| Further training | **HOLD**, no new GPU allocation or queue entry. |

## Locked native score

Percent, official AP50–95 is primary. Native BF16 DETR query head and original
Soft-NMS, one RGB 1024-area view, final cutoff and cap100 in the existing
scorer. H600 labels used for scoring only. Exact prediction SHA256
`fc86d96b6903b4c12002ed015e428f8f7cac228bfd7678486efa94aff857ad77`,
from fixed inference endpoint
`6df1872d992d8e647f1d124ba408d2cdd7c09d65110f301afbbc673c39364482`.
Authority SHA256
`0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d`.

| Endpoint | mAP50–95 | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|
| Swin-L fixed epoch 6 | **31.628806** | 52.692234 | 31.250290 | 10.863447 | 3.054386 |
| Historical C3 Final100, single NMS70/cap100 | 54.148723 | 80.372560 | 55.771814 | 26.145536 | 8.138174 |

C3 reference is [existing R38 proof](../../../docs/MMD_R38_Round8_production_decision.md),
with the same canonical scoring source and the same exact historical C3
candidate SHA as the planned replacement. This is a **descriptive benchmark,
not a controlled architecture or training-dose comparison**: C3 100 epochs /
8,790 optimizer & EMA updates with crop training, different input geometry
and native postprocess; this sequential six-epoch run updated only the
Swin-L downstream trainable components after task-head reset, no EMA.

| Class | Epoch 6 mAP50–95 | Historical C3 NMS70 mAP50–95 |
|---|---:|---:|
| person | 43.7873 | 52.2196 |
| boat | 43.3389 | 62.7565 |
| animal | 49.7242 | 57.4728 |
| seat | 58.8490 | 72.9874 |
| sign | 16.3538 | 43.0512 |
| bicycle | 36.5614 | 45.8777 |
| car | 35.3299 | 50.8191 |
| ball | 13.8259 | 26.0042 |
| light | 14.4946 | 48.6729 |
| garbage can | 25.2414 | 57.1540 |
| uav | 27.6330 | 54.3437 |
| tricycle | 14.4063 | 78.4255 |

Native mAP is 22.520 pp below that historical reference, AP50 27.680 pp
below it, and all twelve classes lower. A single rare class, stricter
IoU, or a pool incompatibility alone cannot account for the observation.
The loss medians across the six complete training passes are 93.858,
55.083, 46.024, 41.493, 40.148, 39.205, at 700 updates each. The optimizer
is visibly fitting this training objective and the descent slows later,
but no earlier locked AP was measured. We cannot distinguish insufficient
dose and learning-rate schedule, frozen feature/domain adaptation limits,
class-transfer calibration, and detector architecture from this one
endpoint. There is no evidence that merely extending the same recipe to
24 epochs will close the gap, and none that the architecture is exhausted.

## The actual mature branch block

`complete.json` recorded literal `AssertionError()` without a traceback;
it did not publish either mature replacement. Read-only checks reproduced
a necessary guard failure, not the numerical experiment. The journal's
actual score sidecar invoked the GPU training interpreter even with CUDA
masked. The unchanged historical mature core requires the exact release
package versions before accepting archived banks. In the launched
interpreter NumPy / ensemble-boxes / numba / joblib were
2.2.6 / 1.0.9 / 0.68.1 / 1.5.2, while the frozen versions were
1.26.4 / 1.0.11 / 0.67.0 / 1.6.0. SciPy and sklearn matched.
The existing canonical replay environment matches all six; the actual
core, source file hashes and 5,161,110-byte C3 candidate all matched their
pinned hashes. The absent traceback precludes claiming this is the only
possible blocker. Neither mature pool entered the recorded scoring result.

A separately approved CPU-only completion can reuse this native candidate
bank, already-scored standalone result and the existing canonical replay
environment, with a new output directory, exact REF replay in both pools,
and no other changes. Do not weaken the environment check or substitute a
parent. This mechanism compares replacement in those fixed pools, not a
leaderboard outcome. Epoch6's historic bank is native post-Soft-NMS; it
cannot be relabeled as raw Top300 or compared as an equal candidate bank
against the future dual-export protocol. No e6 GPU re-export is proposed.

## Protected source, actual resources, decision

The active source was preserved by a same-device non-overwriting hardlink
in its owner-only directory. Original file remained unchanged, inode
10498050, 475,921,413 bytes; real SHA256
`7dc2828e49b02b8b8f5b84956855b2d6fa438336fb0aee130a0dfd3054986b09`.
The CPU-only receipt found 356 non-backbone model state keys, 356 FP32
AdamW state entries at step 4,200, Python/Torch CPU/CUDA RNG and optimizer
LR 1e−6. It binds the SHA256 of the original unchanged official Swin-L
backbone. There is no NumPy RNG in this historical checkpoint, no EMA in
this experiment, and no completed GPU reload/next step. Separate inference
endpoint, not a resume source. The prepared full-snapshot and upcoming
milestone dual-export code did not run on this task.

True GPU lock: 11,248.783 s training + 275.656 s export; formal GPU total
192.075 min. Training loop wall 11,230.803 s and observed epoch median
2.658–2.677 s/update. Native export forward/serialization elapsed
255.861 s; 7,200 fused forward dispatches. Actual total wall through CPU
score 11,525.639 s. Device allocator training peak 6.987 GiB allocated /
7.340 GiB reserved (gate 7.35 GiB); export reserved 2.600 GiB.
Training cgroup peak RAM 7.825 GiB, swap 1 GiB, and train/export CPU
196.393 core-min; native CPU score 0.844 s. Independent e6 verifier
charged 1.504 CPU seconds and 252.2 MiB memory; its 19m36s service wall
was predominantly waiting, not additional TX compute. No effect on the
GPU chain or numerical scoring.

I would not automatically commit the ~9h19 additional train time to the
unproven 24-epoch recipe from this benchmark. Recover the frozen CPU
same-slot readout first if authorized, since distinct error information
could matter independently of standalone strength. Any future optimization
experiment should fix its duration, schedule and evaluation before running,
carry over the checked actual training state, and not use H600 to pick
weights or LR. The negative native result warrants caution about this
recipe, not a ruling on other checkpoints, other Co-DETR variants, or
what happens at full adaptation.
