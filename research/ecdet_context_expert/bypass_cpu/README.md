# ECDet-X: did the mature WBF pool spend the expert's new localization?

**Cold preparation only.** Not AP, not a production decision, no GPU/data-label
read, no new training or queue change. Approval
Sentinel_05ca75666a2481918352398d7d188816 is preparation only; the entry rejects
it for actual scoring. Do not run during the afternoon training or any higher
priority reservation.

## Actual assets retained on TX

#197 ran 1,400 effective steps per arm and sealed 600 H600 images per arm. A
low-priority **read-only real hash check** of both actual compressed banks,
the endpoint receipts, old official score, baseline scorer, and trusted mature
core on TX passed: 0.04 wall seconds, 0.03 CPU core seconds, 23,624 KiB
process RSS. No candidate decode or GT. Mac synthetic role/lineage/coverage
fixtures 3/3 passed. TX cold folder is
~/mmd-work/ecdet-bypass-cold-20261219-Ida3wV; not a job or queue item.

|Asset|ORDINARY|CONTEXT|
|---|---:|---:|
|Native bank SHA256|92173fb09ed4e8c794cd68669a717b54742292c1a2f72045b5b3b922353db992|56e275a9267fb279f42cfd704c71b92898189878b8dac799b8fa4c8174b097ad|
|Bytes / raw rows|6,726,305 / 179,974|6,742,152 / 179,980|
|Endpoint SHA256|741d7931d8e9ae0641afb5d508e1e6788c3e90d437797162886bb4564501e9fe|109f20a9c99beb942b604718b7afb3bf648255099d7b30d3fca22479bfc36da3|
|Prior real H600 native mAP (%)|56.012464|56.186682|
|Old all12 x2 WBF P2E2 / P13E2 (%)|60.409792 / 60.545431|60.395072 / 60.517099|

The exact ordinary/expert S0 score receipt f51df724… was already produced.
Its REF is P2E2 60.376470% / P13E2 60.464079%. No equivalent bypass score is
currently available. Detection candidates by themselves do not show where
loss occurred, and the old score does not eliminate the expert as a
competition asset.

## One frozen contrast, once per real pool and arm

1. **WBF:** identical already-run all12 x2 native ingress (score >=.001,
   existing class NMS70; not the standalone native Top100), 25 original routes
   plus the new source. Reconstruct original .75 WBF/mature S0. Both old
   augmented arms and unmodified pool REF must match the already sealed
   output box/score/label/order exactly on every image, not only equal AP.
2. **BYPASS:** keep exactly the old 25-route WBF cluster membership and
   coordinates. Recompute their original WBF non-overflow score with the
   common 26-route normalization, keeping their actual weighted members.
   New source rows do not enter clustering or averaging: each legal native
   box (original normalization/clipping only) enters as one singleton, with
   the unmodified WBF singleton score 2 x raw probability / (old weight+2).
   This is a role intervention, not a confidence bonus. The common denominator
   is 40.5 or 44.5; tie order is existing mature order first, then native order.
   Both use the identical shared pre200 and valid/score/de-dup rules, actual
   C4/Best side streams, existing R6/R7 visible feature inputs, frozen
   scene-fold TransferExpanded 32-feature credit (no source-kind feature),
   identical sqrt(score x credit), exact existing thresholds, NMS90 and
   overall final Top100. No extra reserved slots. True source/row provenance
   are recorded separately, never used as synthetic credit features.

Numeric score and actual credit input may change when coordinates/consensus
change: same transformation is not forced identical scores. The new row's
score uses no injected score map or copied credit. A separate branch that
uses an after-credit bypass, changes normalization, or omits the class quota
is not authorized or part of this plan. One contrast only, no new target3
arm or parameter search. Report actual E05 mAP50–95, each bypass−own WBF,
bypass−REF and the expert versus ordinary difference of those deltas. This
isolates the extra source's WBF role, not architecture-wide WBF removal.

## Where coverage goes (never inputs to inference)

Finish/lock the two label-free prediction and sparse lineage banks before
opening H600 GT. An exact row key uses source slot, category, score x weight,
and canonical corners; unchanged mature members must be truly unchanged, not
nearest-neighbor join. Carry any genuinely identical duplicate as a
provenance equivalence class. Trace:

- Before source NMS70 → after same ingress; raw old mature pool and its
  actual final coverage, **separately**: pre-fusion availability is not
  credited as a final detection. Pair with target same-class IoU .50/.75/.90/.95.
- Observed augmented WBF memberships with the appended membership projected
  out: same-old-members versus changed membership versus new-source-only.
  On each observed fixed cluster, compare new native candidate geometry with
  merged geometry and count both losses and rescues. Keep changed group
  count separate; do not call split/merge an average-only effect.
- Primary score versus actual normalized singleton, then source-cluster entry
  at strict cutoff/pre200/de-dup, real credit score/rank, NMS90 and actual
  overall Top100. Count GT-covered cases and novel-GT losses at distinct
  stages, with old-final redundancy excluded in the novel tally. These
  coverage tallies are **not one-to-one AP**, TP superiority, additive
  causal AP, or a usable per-case heuristic. The genuine official final
  ap50–95 is the primary result.

A null bypass arm can mean the honest singleton prior never acquired enough
ranking positions. It does not exclude localization benefit under another
integration or imply a promising production result. This diagnostics pool
omits final production SAM/Agree/HS, and remains H600 even if AP rises. Never
interpret this as leaderboard evidence; production requires another decision.
L-transfer code informs exact identities and provenance, not another L job.

## Proposed ceiling for a later separately approved run

**GPU 0; single core CPU 24 core-minutes, wall 32 min, RAM 4 GiB, new disk
128 MiB, swap 0**, label-free canary included. Expected roughly 16–20 core
minutes, not measured. Previous 10-arm real #197 score used 787 core seconds
and 2.43 GiB peak. New workload traces six rather than ten full WBF passes,
but measures alternate pre200/credit/NMS, verifies old output rows and
adds official AP and sparse threshold diagnostics. The two additional
compressed candidate inputs total 13.47 MB plus existing mature caches.
Only new compressed predictions/short lineage/receipts are written, no
copy of underlying data or weights. If the exact label-free prefix fails
or the original replay lock/host caps reject, stop with no partial AP and
don't call the mechanism negative.

Future sole operator uses existing sidecar reservation / replay-heavy lock,
one CPU6 and one numerical thread, CUDA hidden, nice19/io-idle, 4 GiB/0 swap,
LimitCPU1440 / RuntimeMaxSec1920, private independent output directory.
Entry is experiment.py --permit <separately-approved-scope.json> --out
<new exact TX run directory>; permit binds acceptance ID, scope, out, source
hashes and hard limits. Entry checks cgroup, actual deadline/cpu/disk and
refuses to run against an active native GPU task. No schedule, automatic
restart, GPU authority, or queue edit. A small immutable trace/report remains
for valid partial work; no retry unless separately approved.
