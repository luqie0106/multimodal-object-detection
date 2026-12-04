# Candidate-only box analysis interface

All numerical execution is Windows CPU: one numeric thread, zero workers,
BelowNormal priority, CUDA hidden, no torch or detector imports. Preserve active
training and the original candidate/score caches. No production recipe is defined
by this analysis.

`run.py` and `paired_stats.py` are the completed fixed Round8 evaluation.
`box_run.py` is the subsequent box investigation, using `box_inputs.json` and
`box_protocol.json`. It reuses those scores and the SHA-pinned R35 V16 per-GT
census. No AP calculation or head fitting is performed by the box investigation.
The only fusion replays collect previously unretained lineage and check it
against cached final outputs. `box_derive.py` reads saved arrays, never rerunning
IoU, fusion, inference or AP.

## Shared API

- All banks use `{stem: [Box(class_id, normalized_cxcywh, confidence)]}` from
  `e05_competition_eval`. GT ordering is the pinned H600 manifest, then original
  label row order. Do not equate GT-wise maxima with one-to-one recall/AP.
- `box_metrics.localization(truth, banks, dims)` returns finite JSON summaries
  plus aligned IoU and residual arrays. Residuals use the best-IoU same-class box
  for each GT, conditional on IoU>=.5, not score-selected detections. Missing
  residuals are NaN in NPZ only.
- `box_api.trace(per_source_rows, weights)` returns actual frozen WBF outputs
  and cluster members, preserving source index and operation order.
  `quality`, `pretop`, and `greedy` provide shared stage/error definitions.
- `box_run.py --inputs INPUT.json --output NEW_DIRECTORY` consumes already
  admitted candidate and final-prediction caches. `study` points at the sealed
  baseline evaluation index; `banks` declare `name/path/sha256` and explicit
  training overlap; `parents` names the bank(s) to investigate. Default cache
  names use `result_names`; `cached_results` may override each logical
  `PARENT-V16-add4` / `PARENT-V20-add4` with `{path, sha256}`. This permits native
  C3 evaluation outputs without recollecting Round8 or changing baseline data.
  Candidate provenance must first pass the existing native export admission,
  e.g. `r38_r39_evaluate.export` for C3. Do not claim adapter admission from a
  file hash alone.

For C3, preserve its native export identity and original evaluator results, add
its candidate record and logical final-output overrides to a new descriptor,
and use a new output directory. Do this only after complete C3 native export and
unified scoring. C3 and joint-parent production arms are not run by this delivery.

## Reusable artifacts (outside Git)

- `aligned_gt.npz`: `stems`, `gt_index` (within image), `gt_image_index`,
  `q__BANK` GT maxima, `residual__BANK` (dx/GTw,dy/GTh,log(w/GTw),log(h/GTh)),
  `residual_pixels__BANK`, and `stage__CASE__STAGE`. Load with
  `allow_pickle=False`. Every array uses the same 4028-row GT ordering.
- `objects.jsonl.gz`: per-GT identity, normalized GT, original dimensions,
  scene/size/slice, raw-bank IoUs and all traced stage maxima.
- `clusters.jsonl.gz`: new-parent-involved actual clusters touching a GT at
  IoU>=.5, plus pre200 clusters with native new score>=.2. Aggregate counters
  cover all new-involved clusters. Members are WBF internal rows:
  `[class, confidence*source_weight, source_weight, source_index,x1,y1,x2,y2]`;
  source names, final membership and same-GT old/new/fused geometry accompany
  each record. Counts of cluster-GT pairs can repeat a GT.
- `detections.jsonl.gz`: actual final100 rows, scores/rank, same/wrong-class
  overlaps, threshold-wise greedy error tags. No edited predictions.
- `localization_arrays.npz`, `localization.json`, `summary.json`, `derived.json`:
  early reusable residual cache, descriptive aggregates, source/candidate SHA
  identities, final replay parity, numeric resource receipt and artifact hashes.

The final-miss partition is a backward diagnostic hierarchy, not an isolated
causal AP loss. V16 has historical image holdout with shared-scene/selection
bias. Full/V20 overlap all H600 training images; their geometry, residuals and
error rates are training-internal diagnostics. Production decisions require the
complete evidence; no H600 AP veto or independent/additive gain claim follows.
