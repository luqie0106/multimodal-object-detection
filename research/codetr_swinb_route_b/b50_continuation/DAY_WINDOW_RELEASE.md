# Swin-B: E10–E20 day-window lifecycle

**Scope:** original E10→E20 retry only. No E21/E30, no altered batch, precision, augmentations, backbone, optimizer, seed, learning rate, or GPU retry. Only the independently approved final H600 one-pass export (native100 and FP32 raw300). No Test1000. Old #175 files and original E10 sealed assets remain byte-for-byte unchanged. This is a different, dormant source release, not a new claim of GPU execution.

## Exact schedule

- Signed Beijing 2026-12-19: 15:00 open; 21:00 preferred; 22:00 absolute. An extension decision is individually recorded only when the next whole epoch/forward still fits the explicit latest approval and the original resource budgets. Do not start an epoch that cannot finish; no waiting with a locked GPU when late.
- B follows the final actual L-R E8 attempt (`astra-swinl-lr-e7-e8-20261219a`), with safe physical release if it ran. H2/Aux and L-R are separate jobs. No scientific success requirement on unrelated already-released jobs. The old queued #175 must not become runnable as-is; the sole operator controls sequencing and supersession using the live native queue. No direct queue mutations here.
- Fit envelope GPU 125m / CPU 135 core-m / service-wall 135m / RAM 9 GiB / CUDA reserved 7.35 GiB / incremental disk 2 GiB / zero swap. Own phase and model release. Separately H600 GPU 12m / CPU 20 core-m / active wall 30m / RAM 8 GiB / CUDA reserved 7.35 GiB / incremental disk .35 GiB / zero swap. No pooling or new fitting in this retry.
- The E11 estimate is 740 seconds plus 10 release seconds before the exact same-source load restarts. Following estimates use max(630 seconds, sealed previous epoch wall × 1.12 + 16 seconds) plus 10 release seconds. These estimates include the independent checkpoint read; they are not assured duration. Historical step time ~0.85 second. H600 estimate 420 seconds plus 10 release seconds; it is deferred if the separate final E20 reader and the same one forward no longer fit. Deadline also bounds real GPU systemd children, without relaxing any old resource check/OOM behavior.
- Epoch boundaries use the original Linux atomic `latest.ckpt` write/open/commit path. Independent CUDA-hidden child reads the actual staged file and checks absolute optimizer, RNG, sampler, group LR and model scheme before atomic publication. Every completed epoch gets an independent receipt. E20's standalone exact resume/native pair will not be overwritten. Manual owner requests carry the same signed run, nonce and expiry. A timed stop is not falsely represented as an owner request. A previous fully verified epoch remains independently usable on a failed successor save; a new authorization is required for restart and prior resource debits are retained. The new runner is not itself claimed GPU validated; validated E10/two-process GPU restore evidence is inherited.

## Handoff

The scored stage runs under the original separate CPU reserve and replay lock, never in the GPU FIFO and only after native fresh proof and safe release. Forward/export failure, or the external CPU scorer failing, cannot delete already sealed weights or label training as unexecuted. No implicit retries. The genuine terminal receipt is `block-20/complete.json`; independently loaded E20 and forward and score each have their own immutable receipts. The sole operator reads actual statuses and may spend the approved remaining evaluation budget later, never confounding status with scientific AP.

Deployment first verifies exact source manifest and original seals, then produces `queue.ready.json` and `block-20/release-contract.json` without creating a FIFO entry. A second owner-authorized reviewer must place an exact `independent-review.json` tying reviewed Git, manifest, release and spec SHA. Missing or mismatching confirmation is fail closed before any child. Actual Linux CPU tests, genuine historical GPU and future awaited cold admission are explicitly separate.

## Actual native CPU acceptance

Latest tested source is `3505a16dc3c629ce6cea9aa1bef666143169fd18`. The
[receipt](DAY_WINDOW_NATIVE_CPU_RECEIPT.json) records **32/32** inside the
real TX Linux/ext4 systemd service, 4.516 seconds wall, 4.044 core-seconds,
642.3 MiB peak cgroup RAM, zero swap, exit 0 and PID 0 after completion.
The synthetic Torch numerical model is intentional: the test exercises the
actual lifecycle and atomic production functions without GPU or E10 weight
re-reads. The true original E10 model/optimizer CPU and two-process CUDA
restore evidence remains separate and immutable. The first Mac test detected
and corrected a missing timed-release outcome in the deeper restore before
cold r1 staging; the prior preparation remained unregistered. No output
from either preparation is an E20 weight, official AP, queue claim or GPU
admission.
