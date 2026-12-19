# #166 read-only post-E10 asset audit

**No verified checkpoint newer than E10 exists on the formal #166 trajectory.**
There is also no standalone #166 inference weight. The E20 14,000-update log
proves the computation reached that step, not that any tensor was persisted.

## The actual write contract and failure

- The retained TX systemd invocation `23973fd7c3114ec297196bde6a288cf6` ran
  22:09:31–23:48:57 Beijing on 2026-12-18. It invoked the pinned historical
  `b50_continue.py fit-approved-block` with the actual permit and the sole
  output `astra-codetr-swinb-b50-continue-20261218a/block-20/fit` on ext4.
  Exit was 1, PID 0; the release reports no model milestone and no H600 read.
- The original runner's epoch loop (lines 191–232) writes JSON progress and
  one log per epoch, not tensors. The only checkpoint call is after the
  loop, at line 237. No callback deposits rolling/latest/last or EMA, and
  the parent handling timeout/stop only drains the child and accounts for
  the phase. The real traceback ends at line 111's broad `epoch-` guard.
  The creation of a pending directory and both writes would occur after
  that guard. There was no signalled process or matching core dump.
- The exact output tree, including hidden names and parents containing phase
  receipts, has only restore/progress, epoch 11–20 logs, permits and failure
  records. No pending directory, serialized optimizer/model, native pth,
  H600 output, or next-phase receipt. Neither the epoch permutation digest
  nor the logged clock can reconstruct model or optimizer state.

| Source bound by actual run | SHA256 |
|---|---|
| Historical runner | `6f162e5c64f450bf9bc34dd18c6e486921d8941fd41436cd95dcec6ad4f4ba69` |
| Formal fit permit | `30521655158089edba97ab8f6499c603a70db01e474639531ff42ae35add85b1` |
| Formal fit/release failure | `bd5b7d4af3bbcaf693b1eda8cd8ea37da2be00530f82def0b1074411b82c41be` |
| Native FIFO fit result | `f6f6ef5fe8565f03425dd7f17806890dfd3adffb01549971366aded845a51b32` |
| E20 14,000-update log | `1d616a1ae3331be055c4ed420fd525174b24c708eb95742909198b58002df557` |

## Out-of-path checks and exclusions

Metadata-only readback covered all named Swin-B/Co-DETR research roots on
TX, the declared block and stage directories, and generically named
checkpoint-like files in the #166 execution window under research,
operations and the relevant cache. It additionally checked the mounted
MMD backup/archive/training paths (NTFS as well as project ext4), the old
Windows project, and Mac MMD workspace/known local copies and staging.
No path outside the project/authorized storage was treated as searchable;
no checkpoint was deserialized or large remote weight rehashed. The
off-path search is corroboration; the actual one-write control flow,
immediate pre-write exception and exact directory are the decisive evidence.

- **E10 / #147** is the newest formal resume. Sealed at update 7,000:
  `final-resume.pth`, 765,323,445 bytes, SHA256
  `e9d4e5d0e67c7fa5710a42e438696abe5dbf9229d83270cfc5f4c6ddeafb89d5`.
  Verified model, AdamW, scheduler cursor, sampler order and RNG in earlier
  CPU restore; actual separate GPU resume smoke was also completed. The
  paired `final-native.pth`, 504,441,400 bytes, SHA256
  `8d6cbb8eecae731b3bd973aaf48d8919d8bc5a0ecdfb3900bc982f9bbc251ebc`,
  has inference value, not a full optimizer continuation.
- **#164 temporary smoke** is a real saved update 7,002 at microbatch 4,
  765,328,372 bytes, SHA256
  `97a33c75ac28dd9883d6609d4ee4a4e81f371f5c46c9766be86944429cd3ff89`.
  It predates #166, is bound to the smoke permit/identity and keeps E10's
  terminal LR on both updates. The formal B continuation warms on its
  resulting absolute clock, so even the second update is not the formally
  approved trajectory. The second smoke process proved update 7,003 only
  in telemetry, not a new checkpoint. Neither qualifies for formal resume
  or a new independently validated inference endpoint.
- Public initialization and the much earlier last-stage admission belong to
  other trajectories and do not replace E10 or resuscitate E20.

## Future-only source staging

The separately tested code commit `4bee78dbb0ddf0369585abd81c3dc25792c067ef`
was placed in an independent TX source folder. All four copied sources/docs
verified against their signed list. The same official Python, CUDA masked,
displayed the expected `fit-approved-block permit permit_sha256 out` parser
without training. Runner SHA256
`60dc9b035d2410f42ec11e0efb418d04c10adb77468432d45864bc409ee570ce`;
staged-only receipt SHA256
`31b2b6d12ffcabbde49a90a3123207231d366ff6495444d9478db029c360a473`.
This supplies **no training permit**. It does not modify #166, the original
runner, E10, L/Medoid, or the FIFO. No GPU or replay took place.
