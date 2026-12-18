# Swin-L #165: exact isolated E7 start smoke passed

Actual systemd exit 0, original FIFO done, 2026-12-18 ~22:07 Beijing.
The exact E6 / 4,200 checkpoint was loaded on the real GPU in a clean
process; original Train1400 epoch-7 order, two original microbatches,
**one** fused AdamW update 4,201 at the saved **1e−6** group LR.
All **356** active AdamW counters advanced to 4,201 and a parameter
witness changed. Original backbone remained frozen and unchanged.
Actual MSDA counters 60 fused forward, 48 fused backward, no fallback.
The E6 inode/identities were unchanged. No new durable training weights
or checkpoint, no H600/Test1000, no new schedule, no formal continuation.

| Memory measure | Actual reading |
|---|---:|
| PyTorch allocated peak | 7,412,623,872 B (6.904 GiB) |
| PyTorch reserved peak | 7,897,874,432 B (7.355 GiB) |
| Driver current memory, own PID near optimizer step | 7,378 MiB |
| Driver current memory, whole device at same probe | 7,398 MiB, 371 MiB free |
| Host systemd cgroup peak | 4,214,165,504 B (~3.9 GiB), swap 0 |

The **historical 7.35 GiB reserved telemetry line was exceeded by about
5.6 MiB** in this real run: three samples warned normally; no false
CUDA OOM, and the genuine update finished. It does not mean a future
long run has spare VRAM or that this sampled driver reading is its peak.
The actual CUDA allocator fraction was 1.0; no allocator-configuration
variables were injected. Real CUDA/host PSI/swap protection remained.

Hold 26.944671 s; observed cgroup CPU 14.692772 s
(systemd native report 14.701 s), actual confirmed GPU release
12 MiB on the same device and 0 compute PIDs. Next B long training's
precondition can bind the outer receipt; L long training remains on hold.

[Outer terminal](evidence/complete.json) ·
[Exact update and allocator/driver receipt](evidence/exactly-one-update.json) ·
[Dependency and queue seal](evidence/pre-enqueue.json).
