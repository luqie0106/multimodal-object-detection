# Co-Deformable-DETR Swin-B: owner-approved last-stage admission

**Ten actual native 1024-area optimizer updates passed.** RTX 5050, BF16 with FP32-sensitive operations, last Swin stage plus the detector, original four levels and 300 queries. Each update accumulates two real Train1400 RGB images. RPN, RoI, ATSS, two positive-coordinate aux routes, checkpoint replay, active last-stage gradients, exact optimizer scope and frozen parameter versions all passed. Reused the already qualified fused kernel, without rerunning its parity tests: 480 forward and 480 backward dispatches, no reference fallback, 140 FP32 Hungarian calls. No final training checkpoint, H600, Test1000, AP or production inference.

| Update | Seconds | Update | Seconds |
|---:|---:|---:|---:|
| 1 (warm) | 4.2415 | 6 | 0.8353 |
| 2 (warm) | 0.8656 | 7 | 0.8293 |
| 3 | 0.8261 | 8 | 0.8165 |
| 4 | 0.8489 | 9 | 0.8319 |
| 5 | 0.8211 | 10 | 0.8125 |

Measured median **0.82768 s/update** (2.416 images/s), eight-step range 0.81250–0.84887. Peak **3.729 GiB allocated / 3.854 GiB reserved**. 63,404,594 trainable of 125,056,362 parameters. At unchanged pace one Train1400 epoch (700 updates) is about 9m39s. The preregistered ten-epoch forecast `1.2 * (7000 * median_seconds + 600)` is **127m52.53s**, below 210m, with reserved below 6.75 GiB. This measures a short admission, not convergence or full-corpus throughput. The earlier frozen backbone's two steps are not a controlled steady-speed comparison.

## Resources and receipt handling

- Queue sequence 144 finished with worker/FIFO exit 0. Shared GPU lock 27.080 s, then no CUDA processes and the same 12 MiB idle device use as before. Journal-accounted process CPU 17.829315 core-s, launcher systemd reports 17.904 s service runtime, peak host 2.587 GiB, swap 0. Whole bounded review accounting ≤55.19 core-s and ≤52.36 s including conservative allowance for the initial CPU preflight wrapper message-label correction. New run storage was about 223 KiB. The tuple stays within approved 6 GPU min / 10 core-min / 10 wall min, 9 GiB host, 7.35 GiB reserved and 0.25 GiB disk.
- CPU preflight ran the pinned verifier from `08bb0ffc5cd93f80f3a42fcca44034e7bc65bf3c` against 16 independently bound assets (509,762,788 bytes). Expectations derive from #143, the previously certified kernel and the approved `ecd00a9...` source, not a hash of an observed remote artifact recycled as an expected value.
- The original top-level receipt's `ENGINEERING_OR_RESOURCE_STOP` has been **kept unchanged**. After successful exit the transient systemd unit had already been garbage-collected, so the launcher's final D-Bus resource snapshot returned no CPU accounting. The original run preserved all steps, exact timings, successful worker exit, and GPU cleanup. The persistent systemd manager journal for the **same invocation** supplies structured `CPU_USAGE_NSEC=17829315000`, `MEMORY_PEAK=2777788416`, and `MEMORY_SWAP_PEAK=0`. [Independent review](evidence/last-stage/independent-review.json) rechecks these against the original step, identity and deadline certificates. No resource gate was waived and no GPU rerun was made. The independently scheduled L was not held behind this reporting issue.

[Original terminal receipt](evidence/last-stage/complete.json) · [Ten measurements](evidence/last-stage/result/progress.json) · [Worker summary](evidence/last-stage/result/finished.json) · [Systemd structured accounting](evidence/last-stage/systemd-accounting.json) · [CPU verifier](verify_last_stage_receipt.py)

**Decision:** this is enough to request a separately authorized fixed last-stage Train1400 training run, with the later H600 endpoint evaluation already designed. It does not authorize training, last-two/full Swin-B, AP evaluation, model or production promotion. No extra training was enqueued. Record exact cgroup accounting before successful service exit on any future launcher; journal recovery here is not a reason to reacquire GPU.
