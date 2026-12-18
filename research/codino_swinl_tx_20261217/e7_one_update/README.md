# Swin-L E6 → first real E7 update, one-shot restoration smoke only

Preparation only. No GPU access, new FIFO entry or source checkpoint reload
occurred in this preparation. Latest scope: leave formal L on hold, finish
P2 and the separately scoped four RF/DEIM endpoints, then prove two actual
Swin-B resume updates before this one true Swin-L update and B's formal phase.

- Original #145 sealed e6 raw state hash
  `7dc2828e49b02b8b8f5b84956855b2d6fa438336fb0aee130a0dfd3054986b09`,
  475,921,413 bytes, inode 10498050; owner-only preserved inode, previous
  CPU mmap verification passed. Proven same SHA for the original official
  Swin-L and original plan. All 356 FP32 AdamW state entries must load at
  step 4200 before the operation; exactly one optimizer call; every
  active gradient-bearing parameter's counter must advance to 4201 and a
  lightweight parameter witness must actually change. Use the original
  phase-7 deterministic image ordering and both original micro-batches,
  no extra dose. Restore archived Torch CPU/CUDA and Python RNG states.
  NumPy and EMA are **not present** in the old checkpoint; do not fabricate
  these or claim bitwise lifecycle replay.
- Use the original frozen backbone, full heads, 1024-area RGB input
  (actual 1365×768), BF16 custom MSDA path, native AMP with local FP32 losses,
  fused AdamW, LR read directly from the old optimizer group (1e−6),
  original clip and model/no-fallback/gradient controls. Do not invoke
  the exhausted six-epoch LR schedule or the proposed warmup. No new curve,
  archive weight, H600/Test1000 access, or authorization to continue.
- The old 7.35 GiB threshold in original `formal.py:budget_guard` was
  `max_memory_reserved > threshold -> raise OutOfMemoryError` in Python.
  The inspected #145 active source and launcher do not call
  `set_per_process_memory_fraction` or override PyTorch allocator pools or
  environment. Historical true peaks were Torch allocated 6.987 / reserved
  7.340 GiB. The new independent smoke therefore logs **warning** past
  7.35 reserve but has no artificial fatal threshold; the real allocator,
  OOM, CUDA runtime errors, host PSI/paging and hard RAM/swap limits all
  remain unchanged. Exact old #145 source remains unchanged. Record Torch
  current/peak allocated and reserved separately; driver UUID total/free/
  used and this live process's driver MiB are sampled near the optimizer
  step, not assumed to be peaks or equal to Torch values (CUDA context,
  drivers, workspaces, caching visible through different scopes).
- Proposal cap: 5 GPU minutes (includes guards), CPU 6 core-min, service
  wall 6 minutes, RAM up to 10 GiB, requested swap at most 1 GiB, one CPU
  quota, existing pressure, thermal/fatal and GPU lease checks unchanged.
  Do not preempt, and record actual disappearance of active service/GPU
  apps. Final release still needs the actual pinned successful B smoke
  receipt, not a queue status or text promise. No full-run capability
  is added to the executable.

CPU-only [telemetry fixture](test_memory_evidence.py) verifies threshold
crossing warns, an injected fake allocator exception is not swallowed, and
a fake driver illegal-memory error classifies terminally. These are generic
CPU mocks, not actual OOM, driver-runtime tests, or resume results.
