# DEIM P13E2: serial CPU continuation after R20/R16

The seven arms remain exactly as in P13_MATCHED_PLAN.md. No fitting, Test1000,
production, RF, new model inference, or additional H600 arms. CPU 840 s total,
wall 1080 s, one physical core / one numerical thread, GPU and swap zero.

This release reuses the opt-in admission and own-child supervisor at 42f683c
instead of modifying the shared daemon, B trainer, CPU quota or GPU FIFO. It
confines the sole newly allowed reservation to this DEIM service in the
launcher process, and requires a genuine ≥150-update interior B window before
use. It keeps the original 3 GiB remaining host-memory floor after all reserved
tails and the exact 2.5 GiB sidecar cap. R20 and R16 must already be complete.
Admissions use actual CPU6/14 utilization and quota-throttling evidence; the
existing watcher and a separate unchanged B-throughput supervisor remain live.

The original exact replay core/evaluator once measured cgroup peak
2,554,372,096 bytes in the more expansive joint replay. To fit the new cap,
discard only already-verified unused P2/FD05 comparison data. Load and validate
one new DEIM endpoint at a time; spool exact Box objects after the same
native NMS. Read only one image’s three endpoint lists for its seven method
outputs and serialize one image per gzip write; numeric roundtrip is the
existing canonical six-field JSON series. Score one sealed output at a time.
Keep original reference verification and all seven arms; first 32 pass only
if the measured CPU projection and non-file working set permit completion.
The shared source guard remains pinned; helper and formal scorer SHAs are
separate and each checked against immutable release/deployment hashes.
