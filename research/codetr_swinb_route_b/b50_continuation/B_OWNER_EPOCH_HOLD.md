# Swin-B: resumable owner epoch boundary before the next update

**Future-only source and staged queue spec.** No GPU test, official training,
scoring, H600/Test1000 access, change to #175, or change to the live FIFO.
Scope: the existing, approved frozen E10→E20 recipe only. Preserve all prior
checkpoint bytes, the 7.35 GiB hard maximum and the previous per-phase limits.

- `start PIN`, `request_next_epoch PIN OWNER_PACKET PACKET_SHA`, `resume PIN`
  all enter the same `b50_e20_authority.py`; start/resume only render a spec.
  Use one new owner-only run directory and one random execution token per
  attempt. The root Go/queue operation is independent from preparation.
- The owner packet is `mmd-owner-epoch-hold-v1`, task ID, recipe SHA, single-run
  token, explicit owner authorization and epoch, nonce and bounded lifetime.
  During live fit, accept a current/future not-yet-crossed epoch only. The
  request publication and advancement past a boundary share a kernel file
  lock. No duplicate mutation, previous epoch request, or fork of another
  run is accepted. An approved request that has expired is archived without
  being applied. No signals are sent to the trainer for an ordinary hold.
- Each epoch saves model state (active tensors, persistent buffers, pinned
  official frozen parent and exact full fingerprint), AdamW, fixed absolute
  schedule, CPU/CUDA/Torch/Python/NumPy RNG, and next sampler order. EMA
  and BF16 GradScaler are disabled in the original and explicitly recorded;
  there is no partially accumulated gradient at the boundary. A distinct
  CUDA-hidden subprocess in the fit's own cgroup deserializes the proposed
  complete checkpoint, verifies prior frozen/model identity, all state/LR
  groups, RNG and sampler, and pins the actual inode and bytes before atomic
  replacement of `latest.ckpt`. A bad write or failed reader leaves the old
  latest. The epoch runner seals/checks the hold **before the next epoch
  iterator/optimizer update**, returns normally, and the outer wrapper
  still requires the real cgroup and GPU driver release.
- An actual stop becomes `STOPPED_AFTER_OWNER_EPOCH_BOUNDARY`, not a
  complete E20 research result, a failure, or an OOM. It does not export or
  score H600 (including if an owner explicitly asks to hold at E20). E20
  additionally gets its own no-overwrite full checkpoint and native .pth
  pair before publishing the boundary outcome. Every prior artifact stays.
- On an actual crash, the independent-reader-proven last published inode is
  identified explicitly, even if the current epoch staged a newer corrupt
  file. A new owner approval pins prior run, real exit/GPU release, exact
  checkpoint and reader/permit, and deducts all prior lease/CPU/wall from
  the approved caps. It restores original moment slots, scheduler absolute
  cursor, RNG and sampler, not reset or warm restarted. No attempt is
  auto-enqueued; repeated authorized resumes use the same CLI and source.
  A process/driver release that cannot be proved is not an eligible input.
- Eval/report failure cannot remove fit/epoch artifacts, force retraining
  or act as a prerequisite for another authorized fit. No new global FIFO
  dependency/auto-resume is installed. E21+ is still outside this spec.

## Evidence

On TX, the real production training entry's CPU-only acceptance rebuilt
the official B model, opened the actual E10 state (not a smoke surrogate),
restored all 386 AdamW states in six groups, compared 713 model tensors
byte-for-byte to the exact native E10, checked the saved CUDA RNG byte
layout and restored CPU/Python/NumPy states. The real Train1400 loader
yielded the first epoch-11 microbatch from its frozen 1,400-image ordering.
No backward pass, optimizer update, GPU forward or GPU restore here.
Real independent unit exit 0: 11.526 s wall, 8.217 CPU core-seconds,
2.6G cgroup peak (2,638,588 KiB max RSS), zero swap. See the companion
receipt; do not interpret this full-model admission as a timing measurement
for the lighter at-epoch independent readback.

TX Linux/PyTorch: **26 scoped CPU regressions passed**, 2.810 seconds.
Normal discretionary holds E11→E12, distinct authorized restart identities,
real child SIGKILL with a damaged staged E12, exact same E11 checkpoint in
a fresh CPython process, and the first real fixture AdamW step of E12
matching the uninterrupted fixture in draw/loss/LR/scheduler/sampler and
optimizer ages. Injected read/byte/atomic-write failures retain the old
latest. A sealed E11 hold drives the actual downstream entrypoints to
skip H600/export/scoring. Rejection tests cover past, false/invalid/expired,
wrong recipe, wrong execution token and already-published request. These
are lightweight real CPU torch fixtures at synthetic epoch counters, not
competition training. Remaining verification is the first approved GPU
epoch and live guard metering; the previous real GPU E10 smoke is not
relabeled as validation of this implementation.

### Positive CPU-wrapper release regression

An independent review found a new wrapper variable collision: the loop
building systemd properties shadowed the signed permit mapping. After a
successful child, the parent could not read the prior epoch or the phase
budget and would reject a good read. The future-only patch uses separate
`permit` and `prop` variables in the actual source, not just the test.

The operational recovery lease on TX was held by live L, so the signed
production wrapper attempted no new checkpoint IO. Instead the separately
capped, isolated transport harness reused the genuine E10 acceptance receipt
`77c36fe0…`. Both actual systemd transport children exited 0 (29/27 ms)
and the **actual production parent wrapper** wrote digest-bound release
receipts for both the prior and milestone success branches. Peak
5.1/5.4 MiB; zero swap. The children were explicitly transport fixtures,
not additional E10 state loads, actual E20 results, production admission,
or a GPU run. See
[B_OWNER_EPOCH_HOLD_READER_WRAPPER_RECEIPT.json](B_OWNER_EPOCH_HOLD_READER_WRAPPER_RECEIPT.json).
