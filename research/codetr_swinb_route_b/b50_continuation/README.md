# Independent B50 resume entry: CPU prepared only

Original scientific design: [B50 continuation proposal](../B50_CONTINUATION_PROPOSAL.md).
Scope does not provide a GPU permit, a queue task, a service launch, new
scoring, or modifications to #147. The original TX job continues unchanged.
No GPU model, training or recovered-step validation was run in this work.

## The real epoch-10 check, once the current job reports terminal

Use the read-only [guard](b50_guard.py) in order, with the exact TX
project and verified historical Python/tx-pure runtime. The receipt mode
checks the old input/preflight/queue bindings, the real train terminal and
both SHA256s (large I/O, keep nice 19 / idle I/O); it reports
NATIVE_ENDPOINT_ONLY if the resume sidecar was unable to finish. Neither
a path name nor PHASE_PASS on a different scope proves recoverability.

State-fields deserializes the actual resume via weights_only=True and
CPU mmap. Restore-cpu additionally builds the actual frozen-parent
model from the original pinned official weight and checks all Adam ages,
finite FP32 state shapes, true epoch-11 order/flip hash, class/stage scope,
scheduler boundary, all RNG structures and **bytewise reconstructed
model contents against the actual final-native.pth**. Use explicit
CUDA-hidden isolated admission, single thread, at least 5 GiB available
memory with 3 GiB host reserve, nice 19 and idle I/O (suggested hard
parent budget CPU2 core-min, wall3 min, res≤5 GiB, no swap, no changed
files). If machine is busy, report receipt or loaded fields only and do
not claim restoration without the full CPU check. Restore-cpu never
calls CUDA RNG restore or an optimizer step; it must not be represented
as demonstrated native GPU restart. The external parent watcher should
handoff once, not create a second polling loop.

## Genuine future continuation path (not GPU tested or deployed)

[Runner](b50_continue.py) accepts a distinct signed owner permit, existing
exclusive GPU lease and dedicated systemd invocation. It fails closed for
the existing B10 approvals, active directory replacement or different
backbone, data, old frozen source, shape, MSDA cubin or scientific dose.
Sealed old full state is read-only; resume sidecar + restored model are
validated, then actual optimizer groups and moments are restored onto
the GPU. Every subsequent milestone uses its own self-contained
checkpoint and exact parent lineage. It restores all RNG before the first
normal epoch-boundary DataLoader iterator, consumes original deterministic
1,400-image order and flips, applies explicit 7,000→35,000 clock and the
predeclared continuous LR, and verifies true native aux paths, checkpoint
recomputation, useful stage-3 gradients and fused-only execution. Each
10-epoch block writes one atomically published, self-contained full CKPT
and independent tensor-only PTH, with failures leaving the earlier
qualified source untouched. There is intentionally no automatic retry.

The implemented entry explicitly takes one of 10→20, 20→30, 30→40 or
40→50 under cumulative signed resource accounting, so the old exclusive
GPU lane can be released between them for separately approved H600
exports. It does not itself export, score, or bind a new service. A future
formal deployment must stage the original H600 one-forward contract
separately and run a small controlled **real** resume witness within the
newly approved work. Parallel nondeterministic reduction may prevent
bitwise equal GPU replays even when model bytes are proven exact on CPU.

CPU validation **this turn**: static entry compilation and a bounded
no-model test of old epoch-11 shuffle/flip reconstruction, LR continuity
(.10 → .50 → .10), exact 14k/35k update clocks, and outside-target refusal.
The old documented toy CPU next-step Adam equivalence is still only a
toy. There is no new genuine H600/endpoint or GPU result.
