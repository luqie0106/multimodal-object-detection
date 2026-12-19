# Dormant L R4: release-bound milestone provenance

R3 had two reproduced continuity errors: the H600 receipt tried to hash
`train/segment-terminal.json` after a legitimate owner hold produced only a worker
hold receipt; an ordinary failure after complete checkpoint publication but before
the optional `train` link prevented reuse of the exact signed recovery source.

R4 accepts **three named, noninterchangeable proof kinds**: ordinary segment
completion, normal intentional owner hold, and a safely released ordinary fault's
prior-complete checkpoint. It never fabricates any of those terminal records.

- Segment and owner-hold paths bind the actual worker attempt claim, result/exit and
  cgroup release, original request where applicable, and durable checkpoint marker.
- The no-link fault path binds the exact independently approved retained source to
  the prior released outer terminal, E6 parent/release, native path and sealed
  epoch. It creates a convenience link only in the new directory. Old fit directories
  and their receipt/checkpoint bytes are not edited.
- Each provenance record independently opens the exact checkpoint inode through the
  original Torch native inspector to recheck model bits, AdamW state, absolute LR,
  RNG, and next sampler cursor. A subsequent resume can carry the same provenance
  with its true source and digest across separate attempts.
- The evaluation records the actual proof kind and digest, not a canonical assumed
  filename. Board-style H600 conditions are unchanged. A verified released
  evaluation/bookkeeping failure stays scoped to that epoch; subsequent eligible
  endpoint evaluations continue. A previously attempted export remains known even
  if its final marker could not be persisted, so a later handoff does not silently
  run it again. No unknown cgroup/driver release is converted to safe success.
- A bad inherited older diagnostic does not veto an otherwise approved, independently
  verified newer cold training source. If the actual adopted source is inconsistent,
  continuation still stops. A normal owner hold never triggers evaluation in its
  own attempt. New inference can run only in a separately activated continuation
  under the existing fixed resource and model plan.

## Verified scope

The new bundle is a pure deterministic derivation of the deployed dormant R3
preview SHA `a8b0f93427eb6bf1465f72dec278eff8efd2875684fa49aed2b401086e95e0a6`;
all 22 original source pins are checked at build. The new generated preview SHA
is `bf51710e12e3f0f873cb4d04ac034cf28ccd28590081b1e803653b88b8e951c2` and its
dispatcher SHA is `e0b4b91f94dde8610d9d2b6af79a3c66d64ff287c11c6ca09d435a6db7bf75d2`.
It only contains `release.INCOMPLETE.json` and pinned code, never a runnable
approval, FIFO task, or live wrapper modification.

[Linux CPU receipt](evidence/r4-milestone-provenance-cpu.txt): 8/8 passed,
wall 4.11 s, 4.02 CPU core-seconds, 713,320 KiB peak RSS. Evaluated the generated
production `read_existing_epoch` / `export_epoch` functions with the real atomic
writer, 356-slot Torch AdamW serialization/deserialization, the native
Swin-L checkpoint validator and the real evaluation sequencing function.
Covered both E10 and E20 held and no-link fault paths, ordinary segment, multi-hop
fault provenance, RNG mismatch even with a consistent file SHA, safe metadata
failure and unknown-release stop. The fixture uses synthetic tensors and
no GPU process; no E10/E20 training or new H600 evaluation has occurred here.

Prior **real** evidence remains separate: [E7 released, independent CPU open,
4,900 updates, 356 slots](evidence/e7-actual-independent-readback.json);
[previous genuine E6 H600 result](https://github.com/luqie0106/multimodal-object-detection/commit/7a7feb5e6f2d16dd6e05cc66aff06b4ac75f0b06).
Neither qualifies the new R4 E10/E20 GPU branches by itself. No Test1000,
production package, schedule, resource cap, LR, data, or GPU queue change.
