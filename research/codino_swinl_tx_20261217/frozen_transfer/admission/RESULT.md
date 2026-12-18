# Co-DINO Swin-L frozen transfer: approved GPU admission passed

**Decision: `ADMITTED_NOT_LONG_TRAIN`, true child and experiment exit 0.** One original-FIFO run #140; no additional attempt, fallback/offload, long train, AP, retained training checkpoint or production output. H600 and Test1000 were not read. The predecessor’s actual V2 service exited at **13:29:52 Beijing time**; Co-DINO systemd invocation `49d81962682a4676b4fc0e1cf9b0c342` started **13:30:01** and ended **13:31:40**. V2’s outcome is separate. Co-DINO finished with both systemd PIDs zero, the original GPU at 12 MiB with no compute apps, and the dispatcher approved safe handoff.

## Actual qualification

- Same official Swin-L checkpoint `614254c94b57acbff6a4448f7aa5d6315f8483b115438796e2606ce7a62712fe`, original 1024²-area aspect-ratio transform, **1×3×768×1365** on all four ordinary Train1400 microbatches. Exactly two accumulated updates (two microbatches each) using only the approved GPU fused AdamW profile.
- Both real updates changed representative parameters in all seven required neck/encoder/decoder/query/RPN/RoI/ATSS groups, with finite nonzero gradient norms. Every loss was finite (141.85–154.89 across 82 parts). GPU logging checked Swin parameter/buffer versions, eval/no-grad and no Swin optimizer exposure. The prior CPU result also verified the Swin parameter/buffer hash bit-for-bit. **39,625,585** parameters remained trainable; the higher number nested under the pre-freeze weight-loader source record is not the optimizer's trainable count.
- CUDA stem and on-device encoder forward/recompute passed BF16 checks. **The four actual CUDA Swin output tensors were FP32**, 94,666,752 bytes together per sample, not the half-sized BF16 output seen in the CPU fixture. Retaining native promotion is part of this run; no blanket cast. Hungarian FP32 path: **28 calls**. MMCV focal bridge in real CUDA: **24 forward, 24 backward**. CUDA autocast used no GradScaler; matching and sensitive loss/custom-op boundaries remained FP32.

## Metered resources

| Quantity | Actual |
|---|---:|
| GPU lock, including shared startup sampling and drain | **108.089 s**; cumulative **203.590 / 600 s** |
| Service wall / CPU | 98.839 s / 96.440 core-s |
| GPU allocated / reserved peak | 7.1517 / **7.2598 GiB** (92.4 MiB below the 7.35 GiB guard) |
| Model-loaded GPU allocated / reserved | 0.8824 / 0.8984 GiB |
| Actual fused AdamW state | 317,006,104 B |
| Host cgroup memory peak | 3.7594 GiB |
| Applied host MemoryHigh / Max / SwapMax | 8.000 / 9.1128 / 1.000 GiB |
| Result artifacts | 10,642 B at pre-terminal service snapshot |

The host shared guard passed initial stability, no pressure stop, and no dynamic limit adjustment was needed. The GPU high watermark cannot separate live activations, workspaces and the allocator; no per-task swap peak was emitted in the service receipt. No retry used the remaining budget.

## Investment decision

**Do not start a full training run on the current recipe.** Update times were **46.44** and **41.95** seconds; the two-update median **44.19 s/update** at effective batch 2 gives an order-of-magnitude estimate of **8 h 35 min per 1,400-image epoch**, not a measured epoch. Combined with only about 92 MiB of reserve to the gate, this is useful proof the official frozen model can update on TX, not evidence that long training is a practical competition investment. Any speed/coverage change or formal training still needs separate review and authorization.

[True completion](result/complete.json) · [GPU proof](result/probe.json) · [Step evidence](result/steps.json) · [Systemd/service](result/service-result.json) · [FIFO wrapper](fifo/admission.result.json) · [Hashes](GPU-SHA256SUMS).
