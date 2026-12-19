# EDGE320: cold successor to pre-lock #180 resource stop

The first service's terminal sha256 is
`19e69198a4c727b26d5009107debe9d3d9bbd7b490e656fd938b8cf5aff31d0d`.
It drained with idle driver and no feature claim, GPU lock time zero, CPU
8.045933s and active wall 29.054329s (both already include original
prep). The expired other job's reservation was removed under the native
rules. This successor does not edit the previous attempt or shed its
accounting. It debits another 8s to cover cold preparation/handoff, leaving
2,083.954067 CPU-seconds and 2,362.945671 active wall-seconds at most,
before ordinary safety cutoffs; GPU remains 1,200 seconds, peak host 5
GiB, peak reserved device 4 GiB, cumulative new disk .60 GiB, no swap.

The original B700/label-free H query tables, E7 authorization, persisted
release and independent CPU readback have exact identical bytes. The
image extraction, spatial descriptors, fitting, REF/EDGE/PERM scores,
and all resource guards retain the original code. The cold successor
has an independent directory, old FIFO/lock, a unique ID and fresh
systemd exit receipt. Require formal #180 and §3 safe terminal releases,
fresh native guard and lock/driver checks, plus normal verified E7
handoff. No automatic retry or claims of features/AP.

Before a *separately authorized* one-shot launch the coordinator must
write `resume-owner-permit.json` to the new root with exactly
`owner_approval` (latest verified owner continuation message, not the
old general approval) and `prior_attempt_sha256` (above), then use the
existing FIFO. The cold spec by itself cannot start extraction.
