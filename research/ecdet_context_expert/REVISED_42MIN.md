# One owner-authorized exact-dose run, after the #193 projection stop

Owner selection Sentinel_66db3b437c6c8191be58d859e08dc9ab. New scope
ecdet-x-context-paired-20261219a-r1, no change to #193 and its guard/receipts.
Billed cumulative caps: GPU 2520s, CPU 3600 core-s, active wall 3900s,
RAM 9GiB, CUDA reserved 6GiB, new disk 5GiB, zero swap. From sealed #193
receipt ac0aab60996d0277606613f8ad2be180dc42d589aa964586d28754eef768670d
deduct 29.50261731581122 GPU seconds, total 27.326956 CPU core-sec (including
old CPU preflight) and 35.11489478981184 active wall seconds. New cold
proof also counts. Time waiting behind another task does not count as work.

## Same experiment, accurate resource measurement

Both ORDINARY and CONTEXT start at step 0 from the already verified true
Train1400 IRX-unrelated RGB ECDet-X Final50 EMA. The prior 31 completed
updates from ORDINARY had no usable checkpoint. Do not imply there is a
restart from update31; credit no lost update. Use identical full original
2 × 1400 formal work, unchanged transforms/seeds/optimizer/LR/EMA, two true
full H600 candidate exports, same frozen all12/target3 versus original REF.
No H600 before the inference phase, no Test1000, no new SAM, no alternate
partner or extra training/probe.

For each arm's first 32 effective formal optimizer calls, timing hooks
record the first eight including worker/context startup separately and use
the next 24 (average and empirical P75) to estimate remaining net fit,
with an 8% margin. Reserve two remaining native exports (2 × 300 secs),
every still-unwritten epoch's independent save (18 secs each), and future
other-arm cold setup (35 secs). Publish the real startup/timing/split
values and the actual budget decision before proceeding. If stopping
after successful #32, the next pre-step halts after #32 EMA; no hidden
updates, no attempt to train only one arm to claim science. Existing hard
real caps apply continuously and cannot be overridden by a projection.
The actual expected broad first-run data bounds and diagnosis are in
FIRST32_STOP.md. Formal performance may differ from conservative estimate.

## Deployment evidence and sequence

Carry the original immutable CPU true-parent and two-data-item receipts
only after exact previous receipt SHA, actual old no-checkpoint/clean
release lineage, and original full weight inode/size/mtime all match.
R1 preflight changes only resource/transport and timing logic; no reason
to re-read the 800MB file or reconstruct the same neutral model on CPU.
True old CUDA-hidden evidence remains identified as inherited. New test:
synthetic separated-time canary confirms a one-time cold interval is not
multiplied and actually slow intervals reject; no GPU or real optimizer
update in this cold test. No successful GPU start or result before the
actual new native service.

seal_deploy runs after freezer evidence, output exact ready/spec; non-author
reviewer signs both and original debit. Only sole operator opens the
original native FIFO after H2's real safe terminal under requested order
(and establishes standard subsequent manual barrier before independent CPU
score). This is a single fresh scheduled job; no automatic native retry.
The original #193/#194 and all current L/B/production assets remain untouched.
