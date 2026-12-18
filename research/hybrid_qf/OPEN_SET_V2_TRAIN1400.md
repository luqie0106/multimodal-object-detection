# V2 Train1400 arm and locked H600 evaluation interface

**Preparation only. No training or GPU, no H600 read or scoring, no queue change.**
[CPU-verified architecture](OPEN_SET_V2.md) remains unchanged; this separate
entry consumes admitted same-forward input archives through `Split`, not a
new cache format. The example below specifies fields, not a signed plan.
Use the established shell/environment/score implementation.

## Scientific and execution contract

- Same frozen A-only native detector endpoints D_A, E_A, R_A for every split.
  A packs **training-in detector** queries; B packs detector-unseen queries.
  D and R use NRF rows/query_id/hidden. E uses archived same-forward FP32
  native/top_flat/hidden. TTA/other auxiliary streams remain off. Each split
  is required to cover its complete official manifest, never supplemented
  with rank-matched geometry or another detector's embedding. A+B are
  Train1400, not Train2000.
- Main **A4→B8**, control **B4→B8**. Equal initialization/seed; each 8,400 image
  exposures, 2,100 optimizer updates with four-image gradient accumulation,
  final B order exactly identical. AdamW 3e−4, weight decay 1e−4, clip 1,
  BF16 encoder/head compute, matched objective in FP32. No phase restart of
  optimizer, EMA, early stop or best checkpoint selection; criterion is fixed
  final. These arms test exchanging part of B exposure for A at fixed compute,
  not a causal claim about scene diversity or learning from in-sample A.
  The first 40 updates count; > resource forecast stops without shrinking data
  or silently optimizing the scientific contract.
- Primary comparison on H600 same-parent transfer: open V2 A4→B8 vs B4→B8
  and same-endpoint REF*. Report H600 (A/B image-disjoint but some scenes
  shared) and **H145** (scene groups disjoint from both A and B, verified from
  the fixed manifest). The active pool has no Top92 or quota. Ordinary REF*
  candidates can be displaced across all 100 seats. Original REF remains
  the separate untouched disabled path, not a fifth pool member or active
  protection. No H fitting, calibration, threshold choice or parent choice.
- Transfer to a truly mature P2/P13/IRX pool is a different stage. It needs
  matching feature exports, its own cost and approval; the present hard-coded
  checkpoints reject mature replacements. If mature parents have seen H600
  labels, that result is not an independent evaluation. B700 plot or H600
  result is not production.

## Inputs, service boundaries and fail-closed behavior

A separately frozen plan supplies: `sealed:true`, `authorization` message ID,
`gpu_lock` existing lock path, `archive_admission` verified JSON file,
`scene_manifest`, `training` with the fixed schedule above and seed,
`limits.train` and `limits.eval` each with `gpu_s` and `reserved_bytes`,
and `splits.{A,B,H}` each with `coco` and `banks.{D,E,R}` arrays of
`{"path": ..., "sha256": ...}`. The existing runtime remains responsible
for protecting cumulative CPU, disk, GPU and service wall time; stage
limits must fit the authorized total, not multiply it. A file admitted in
`archives` is keyed by the same canonical path and records source kind,
split, full weights SHA, native precision, file SHA and bytes. This is the
existing export receipt expressed once for the runner, not re-exported data.
H extraction is a separate envelope, and mature 3-stream extraction is
not hidden in it. Prefer documented H371 shards exactly matching the pinned
endpoint; only missing stems/precision should be newly authorized.

- `train PLAN OUTPUT_DIR` requires the existing inherited, exclusive TX
  GPU mutex and reads A/B only. Logs include real successful updates,
  preflight throughput and retained checkpoints. Any budget/identity issue
  stops without silently restarting a completed arm.
- `eval PLAN OUTPUT_DIR` opens the H **features** only after both final
  checkpoints and receipt match the plan; annotation manifest is opened
  for image identity, never used by the model. One frozen forward produces
  standalone predictions and actual original/new/REF selection counts.
- `score PLAN OUTPUT_DIR` is a distinct CPU-only phase after GPU release;
  it uses the canonical 12-class official scorer once over H600 and H145.

There is no deployed or signed run plan. A three-stream same-forward query
capture is missing; B waits for #122 and its native identity receipt. A and H
need their own verified native banks and approved resource limits. Only the
Python static check was run for this entrypoint.
