# Last-stage Swin-B transfer: fixed Train1400 fit and locked H600

**Actually queued as #146 behind running L #145.** The existing persisted FIFO
accepted the one authorized task, and the locked queue read-back showed L
running, B waiting and no global pause. Enrollment is not training progress.
The sole software dose is the original
[`ecd00a9` formal recipe](FORMAL_TRANSFER_PROPOSAL.md): 7,000 updates / 10
epochs on the official Train1400 list, 46-seeded deterministic data/flip,
1024-area original aspect, four levels / 300 queries / all true auxiliary
heads, only final Swin stage unfrozen, fixed group rates and warmup/cosine,
BF16 with FP32-sensitive operations. No EMA, no alternate trainable scope or
GPU parity repetition.

The fit and dependent export each have distinct permits, idempotence stops,
resource guard and persistent systemd lineage. Export is skipped if the fit
does not seal its own valid epoch-10 native checkpoint. The CPU scorer is
an isolated no-GPU sidecar that starts only after export was sealed and CUDA
reclaimed; it does not require the shared GPU lock. If resource admission
prevents CPU handoff, preserve the already exported native asset and report the
unscored state, not a scientific negative.

- Fit hard limits: GPU 210 min; CPU 350 core-min; wall 245 min; 9 GiB RAM;
  reserved 7.35 GiB; +2 GiB disk, no swap.
- Dependent fixed H600 stage limits: GPU 12 min; CPU 20 core-min; wall
  30 min; 8 GiB RAM; reserved 7.35 GiB; +0.35 GiB disk, no swap.
- Same existing global GPU lock, dynamic host guard, no other CUDA jobs
  attached to this service. Actual persistent accounting recovered from the
  manager journal, avoiding the old transient-unit accounting gap. No automatic
  retries, no Test1000, and no production run.

## Locked score-only H600

Before any label parsing/AP, the fit and H600 files were CPU SHA-verified
using [the existing independent preflight tool](../../docs/ASSET_SHA_PREFLIGHT.md).
Official image-only manifest has 600 unique stems in the historical order;
none is among the 1,400 training images. Annotation bytes are pinned, not used
for fitting, and the export process receives only image metadata. H600 is an
existing, reused evaluation split; no fresh scene-independent claim.

The pre-label lock is **native standalone only**. Mature C3 is an eligible
historical comparison in role (whole-image RGB, independent ancestry,
Train1400), but its exact source contract is raw300 FP32 square 1024 supplied
before NMS to a weight-four slot. The two frozen E2 recipes use a different
raw300 weight-two ECDet slot. This fixed B permission only provides native
Top100; replaying either as if it were the same mature source interface would
misstate the comparison. Therefore no pool trial, no expansion of the native
output, and no claim about unique pool contribution. The scorer returns the
frozen twelve-class official mAP50–95, AP50, AP75, AP90, AP95 and class details
at the single epoch-10 endpoint, with no parameter/model selection.

[Queue read-back](evidence/b10-queue/queue-readback.json) ·
[CPU preflight](evidence/b10-queue/preflight.json) ·
[Comparison lock](evidence/b10-queue/comparison-lock.json) ·
[Sealed inputs](evidence/b10-queue/inputs.json) ·
[Dispatcher and scorer](dispatch_b10.py)
