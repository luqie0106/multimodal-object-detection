# R38 C3 × Round8 production decision

Completed: V24–V27 are frozen in `mmd_r38_round8_production.json`.
See `docs/MMD_R38_Round8_production_decision.md` and the hash-verified complete
per-version stream/checkpoint expansion in
`docs/evidence/r38_round8/resolved_versions.json`. Test execution awaits user
authorization; new C3/Best/Final Test candidates are not yet admitted.

This bounded continuation reuses the signed Round8 eight-artifact census and
R35 GT ordering. Numerical execution is Windows CPU only, after R38's complete
training/export/scoring pipeline has exited successfully and other training
tasks have stopped. Mac handles code, SSH, receipt checks and report writing.

## Execution

1. `increment.py`: verify R38 stages, all 100 epoch receipts, Final100 and full
   checkpoint bytes, native export identity and the eight Round8 artifacts.
   Compute only C3 residuals/coverage and compare them with existing arrays.
2. Write `protocol.json` after inspecting this increment. It fixes a bounded set
   of actual joint cases and doses before their evaluation. Historical scores
   are reused. Existing V16 C3 output is replayed solely to collect lineage.
3. `joint.py`: four image-sharded processes, two numeric threads each, Normal
   priority. Original NMS70/WBF75/RealCredit/OOF heads and R6/R7 witnesses.
   Collect actual clusters, stage coverage, output errors and score only new
   cases. No baseline reproduction, new heads, bootstrap or weight grid.
4. `prepare.py`: hash-only inventory of sealed production caches, original
   deployment head and W's 4000 existing views. It does not load Test prediction
   rows or images. Freeze selected V24+ definitions and stop for authorization.
5. `derive.py` summarizes saved joint arrays once; `freeze_check.py` validates
   the frozen source/weight/evidence identities without running fusion or Test.

Each stage uses a new attempt directory, separate stdout/stderr, persisted exit
code and Task Scheduler ownership. `wait.ps1` waits for the exit record without
streaming workload logs. Preserve failed attempts if engineering repair is
necessary; never change scientific parameters to recover a score.

```powershell
pwsh -NoProfile -File research/r38_round8/launch.ps1 -Stage increment -Attempt increment-01
pwsh -NoProfile -File research/r38_round8/wait.ps1 -Attempt increment-01
```

The former one-thread/workers=0/BelowNormal rules were scoped to protecting
active R38 training. This task's explicit CPU authorization supersedes them for
the new runner; historical scripts and their recorded environments stay pinned.
Four processes × two numeric threads fit the verified eight-core/16-thread
Ryzen 7 H 260. Work is sharded by contiguous image blocks to preserve GT order.

V16 is historical image holdout with selection/shared-scene bias. V20 includes
Full trained on all H600; OOF ranking does not remove detector training overlap.
Coverage unions and residuals describe geometric opportunities; actual joint
outputs determine whether they survive the frozen interface. Neither V16 gains
nor V20 losses provide a direct online prediction. AP is diagnostic, not an
absolute production admission threshold.
