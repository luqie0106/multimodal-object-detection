# Route A #142: native CUDA parity and full-size engineering benchmark pass

**Completed once, actual child/systemd service exit 0; `ADMITTED_NOT_LONG_TRAIN`.** User approval for this run and the B parity-only condition was recorded through the original persistent worker. Queue #142 used the original shared GPU lock, unchanged frozen V4 and isolated V5 code. Independent service `mmd-astra-codino-msda-route-a-20261218a.service` invocation `b80ea28304544407a5eafb32191f87bd` ran 13:54:36–13:55:05 Beijing time. No benchmark failure was hidden by the wrapper, no retries/fallbacks, no long training, no checkpoint promotion, AP, H600/Test1000 access or production changes.

## Real parity, independently passed before model benchmark

[Sealed real CUDA parity](receipts/result/parity-verified.json) SHA256 **d15322b2658a984e9f5a67e498955ab132fe6373c6f9d91ad3ce5edc16bceab8**. The confirmed SM120 cubin was the official-upstream FP32 fused specialization SHA256 **ddeacd131db7b57e373e2766c27a033b3a1929ed27c84fae2ddb283e6b4508f7**. Four actual cases on RTX 5050: four-/five-level geometries, batch/group offsets, noncontiguous tensors, out-of-bounds samples, non-default stream and BF16 outer precision. True native calls 4 forward/4 backward, no reference dispatch in the candidate. All four quantities within their locked relative + absolute tolerances. Across FP32 readouts, largest absolute discrepancies were forward **2.38e−6**, dValue **1.53e−5**, dSamplingXY **1.83e−4**, dAttention **3.81e−6**. Both BF16-output cases matched exactly on the fixture; BF16 external gradients passed their predeclared tolerances.

The parity-only published receipt allowed independently approved B to queue behind A without requiring A's later throughput. It is bound in `service_receipt.parity_sha256` in the outer receipt. The outer wrapper does not duplicate the hash at top level; no raw authoritative receipt was altered.

## Throughput and resources

| Actual measure | Route A |
|---|---:|
| Two warm-up effective updates | **5.8693, 2.6692 s** |
| Four timed effective updates | **2.6651, 2.6696, 2.8202, 3.0138 s** |
| Timed median / throughput | **2.744885 s/update**, **0.728628 images/s** |
| GPU peak allocated / reserved | **6.9231 / 7.2754 GiB**; 76.4 MiB below 7.35 GiB reserved gate |
| Actual GPU lock / historical aggregate | **38.6516 s / 242.2414 s of 600 s** |
| Service CPU / wall / memory peak | **28.8910 core-s / 29.4121 s / 3.2935 GiB** |
| Applied swap cap / actual host pressure | **1 GiB** cap; shared memory guard passed, no runtime stop/cap lift |

All twelve actual RGB microbatches used the same official frozen Swin-L, resolution contract **1×3×768×1365**, query/DN/complete auxiliary paths, BF16 AMP and original optimizer. All six updates proved finite nonzero gradients and changes in neck/encoder/decoder/query/RPN/RoI/ATSS and immutable backbone. Model-path counters—not counting parity—were **360 true fused forward, 288 true fused backward, zero CPU fallback**, 1 layout construction plus 35 cache hits. GPU recovered to 12 MiB, no process and the safety handoff passed. Whole end-to-end losses are finite and not bit-identical to #140; fixed-weight input/optimizer protocol remains, but a kernel-equivalence tolerance is not a claim of bit-identical trajectories.

- Like-for-like first four actual image IDs/order, shape, batch/accumulation, and effective-update definition: #140 **46.435 + 41.951 s** versus A **5.869 + 2.669 s**. Total elapsed ratio **10.35×**; this is the paired warm-up window.
- Comparing A's **four measured** updates with #140's **two measured** admissions yields **16.10×** (0.7286 vs 0.0453 images/s); different measurement windows, not a steady-state matched speed estimate. The new fused operator, metadata and test synchronization changes were tested together, not ablated.
- At the new measured median, 700 batch-2 updates imply **1,921 s ≈32.0 min per 1,400-image epoch**. This is an extrapolation from four updates at one common input shape, not a measured full epoch. Peak allocated dropped **234.1 MiB**, while allocator reserved **increased 16 MiB** vs #140; no blanket claim of new VRAM headroom. Different shapes/data distributions, longer-run memory and precision/ranking still need evidence.

[True completion](receipts/result/complete.json) SHA256 **ef28fec7f628859ffa85ddc2207ff666573afab8903480dee7ffb6836b3917e1** · [sealed steps](receipts/result/steps.json) · [actual launch binding](source/route-a-queue-registration.json) · [hashes](SHA256SUMS).
