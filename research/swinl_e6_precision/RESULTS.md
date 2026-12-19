# Swin-L E6: five-arm H600 precision and head evaluation

**Complete.** One trunk/encoder/decoder forward on each of 600 H600 RGB images, five decoded outputs, no training or Test1000. The old L native output was exactly reproduced on 600/600 images. CPU-only scoring then reproduced the historical native AP and used the same candidate identities, fixed pool rules, and unchanged non-L streams. [Population and member manifest](POOL_SCOPE.md).

## Formal mAP50–95

The E05 column scores each output on its own. The mature columns score the **same L ×2 slot** replaced by the specified output, retaining native B E10 ×2 and original C3; the comparison for each pool is its own native L+B baseline, **before SAM**, not leaderboard AP. Brackets are the paired 95% intervals on the mAP difference (percentage points).

| Arm | E05 standalone | P2E2 L+B (%) | Δ vs native (pp) [CI] | P13E2 L+B (%) | Δ vs native (pp) [CI] |
| --- | ---: | ---: | --- | ---: | --- |
| Native | 31.62881% | 60.53413 | 0 (reference) | 60.52374 | 0 (reference) |
| Offset arithmetic only | 32.06122% | 60.53725 | +0.00312 [−0.00654, +0.01510] | 60.52541 | +0.00168 [−0.01485, +0.01123] |
| Full FP32 box decode | 34.41913% | 60.54752 | +0.01339 [−0.05678, +0.06979] | 60.48395 | −0.03979 [−0.12540, +0.02639] |
| ATSS | 35.10423% | **60.58789** | **+0.05376** [−0.03649, +0.12444] | **60.57878** | **+0.05505** [−0.08928, +0.13167] |
| RoI | **35.32151%** | 60.51902 | −0.01511 [−0.08997, +0.07782] | 60.54836 | +0.02463 [−0.08264, +0.13764] |

- Native BF16 class-offset arithmetic collapsed 31,390 of the 180,000 selected pre-Soft-NMS boxes (17.44%). The offset-only and full variants preserve the same original flattened Top300 score/query/class IDs. The full variant recomputes the real outer regression residual plus its reference in FP32, not the final internal decoder reference. The offset-only condition does not undo earlier geometry rounding.
- Full FP32 improves the single-model mAP by **2.79033 pp**, AP90 by **3.54119 pp**, and AP95 by **1.66237 pp**. It does not transfer to a consistently stronger mature pool. Approximate standalone differences are not an estimate of ensemble or online gain.
- ATSS is the strongest tested replacement in both S0 pools (positive in 3/5 and 4/5 scene folds); intervals still cross zero. The ATSS change loses 31/22 and adds 18/15 IoU .90 matches in P2E2/P13E2, respectively, so the gain is not evidence of stronger strict localization. RoI ranks first alone but has AP95 of 0.69278% and sign reversal across the two mature pools. The two auxiliary branches share main encoder maps, and neither was added as a new source vote.
- The result favors retaining the full-decode improvement as a verified model endpoint and ATSS as a low-priority, fixed L-slot production hypothesis **only if separately authorized**. It does not justify combining heads, reweighting either pool, reading Test1000, changing the best package, or deferring the next independently approved training experiment.

## Actual resource and asset receipts

- Original #189 failed before image/CUDA work on a dependency import and still occupied **12.21169 s** of the canonical GPU lease. One authorized import-order recovery #191 completed in **374.50480 s** lease, total **386.71649 / 480 s**. The real child consumed 357.78823 core-seconds; 364.07766 s wall; host peak 4,326,027,264 B; CUDA allocated/reserved peaks 2,127,680,512 / 3,154,116,608 B; no swap. The manually held #192 was actually consumed; no subsequent GPU/longtrain started.
- CPU scoring was independent after GPU release, with one physical core, CUDA hidden, no swap. 160 replay blocks and 8 arm receipts, **663.63797 core-seconds**, **666.72517 s active wall**, host peak 2,508,566,528 B. Termination was real systemd exit 0, inactive PID 0 and empty cgroup; leases were observed free, driver 12 MiB with no CUDA compute apps.
- Observable protocol algorithm/source: `02aefbb1c36426c08080db50eb449a9ec3a7e233` and independent review in `evidence/r1-independent-review.json`. Native checkpoint SHA256 `6df1872d992d8e647f1d124ba408d2cdd7c09d65110f301afbbc673c39364482`.
- Combined **five-arm bank**, 34,714,005 B, SHA256 `1c5ef9c156c7dfece7247d63b826276967b7bd9fc9b0ed2384f3a9100142525e`, remains in the isolated TX run `astra-swinl-e6-h600-precision-20261219a-r1`, not pushed. Same run retains raw RPN proposals, exact original query IDs, five output arrays and sealed replay block banks.
- [Aggregate formal scoreboard](evidence/r1-formal-dual-pool-result.json) SHA256 `fe764b5b276d7586efa0cd101545171596628f0ec7a5f4f22559fb261e7c27ef`. [Systemd score terminal](evidence/r1-score-terminal.json) binds that SHA; [post-terminal release check](evidence/r1-observed-terminal-release.json) records actual driver, queue and locks. Raw model weights, image rows, predictions, labels and online packaging are not in this report.
