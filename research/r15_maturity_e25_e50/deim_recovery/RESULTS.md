# R15 maturity checkpoints: DEIM delivered; RF remains lineage-blocked

Beijing time 2026-12-18, original FIFO #162 and the single owner-approved
DEIM-only import recovery #163. This is a historical H600 same-family
comparison, not an untouched new confirmation, ensemble proof, or online
result. No inference on Test1000, model fitting, or production change.

## Actual files and release

- #162 original: actual native exit **77**, safely drained to **12 MiB /
  no compute process**; lineage gate not a scientific vote. RF accepted
  the expected E100 checkpoint and EMA, but exact replay on the eight
  fixed frames failed: 5 differing image counts, 2,353 common ordered
  rows, all 2,353 coordinate-different, 1,622 class/order mismatches and
  2,134 score differences. Same archived RF 1.12.1 package normalized
  hashes across the 11 historically pinned files. No RF E25/E50 inference
  and no extra full mature forward. DEIM did not reach a first forward
  due to missing archived imports. First real native receipt is retained.
- #163 recovery native exit **0**, E100 fixed witness **2,400 rows exact**:
  no class, coordinate, score, order or row count difference. Two distinct
  600-image candidate banks, valid and sealed. Active state inactive,
  true driver release **12 MiB / zero compute** at ~22:05 Beijing.
  B smoke can proceed independently; CPU scoring did not hold the GPU.
  No redundant 600-image E100 pass.
- [E25](evidence/attempt2-e25.json) native bank SHA256
  `96ce5f874026ca53c640688ddadd8ddc311485a053aec535025e6c2911b2d3cf`.
- [E50](evidence/attempt2-e50.json) native bank SHA256
  `9d3f6230c3bfcb32dcb55ed061eaf1c8b25c3a6d0833da472447d1cf487fd1f2`.
  Separate native-rank/geometry receipt per endpoint. Candidates remain
  on TX and are not committed. [Real completion](evidence/attempt2-complete.json)
  · [E100 witness](evidence/attempt2-e100.mat.json)
  · [first failed RF witness](evidence/attempt1-rf-e100.json).

## Official matched single-model result

Compared only actual fixed endpoints. Same 600 image manifest, 4,028
original GT, 12-class E05 AP101 strict-recall envelope, float32 .001
threshold and final Top100. Before scoring E25/E50, the E100 scorer
exactly matched both archived candidate-row outputs and all five
overall metrics. CPU read/scoring was on Mac, not the TX GPU worker.

| Original raw / no native NMS | mAP50–95 % | Δ vs own E100 (pp) | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|---:|
| E25 |49.14732|−4.67652|76.57083|49.71268|18.67850|7.43810|
| E50 |52.09986|−1.72399|78.56632|52.96268|22.62703|8.81837|
| E100 |53.82384|0|79.39171|56.16801|23.71290|12.32424|

| Original class-aware native NMS .70 | mAP50–95 % | Δ vs own E100 (pp) | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|---:|
| E25 |49.07171|−4.76390|76.81281|49.44335|18.52161|7.41175|
| E50 |51.84355|−1.99207|78.77263|52.52829|22.43356|8.79756|
| E100 |53.83562|0|79.57426|55.97239|23.67815|12.31931|

[All threshold AP, per-class data and reuse stamp](evidence/same-family-native-ap.json).
These results establish native maturity gains for this exact DEIM path only.
They do not establish that early endpoints provide no unique information, or
that early+late improves an ensemble. No mature pool counterfactual, paired
scene interval for a pool, or joint RF×DEIM experiment was created: RF's
input boundary remained unresolved and the single-stream assay does not
substitute for a frozen exact-pool replay. Preserve these banks for an
explicit future same-slot/append question under the appropriate exact REF.

## Real resources

#162 charged 10.6891525 GPU lock-seconds / 8.839 actual systemd CPU seconds.
#163 charged 282.180579 GPU lock-seconds / 279.709 systemd CPU seconds
(282.152 total dispatch wall; native cgroup 281.991 s / ~2.8 GiB peak host);
reserved 446,693,376 B / allocated 329,491,456 B max across the three
DEIM phases. No swap allowed. Combined real GPU hold **292.869731 s
= 4.88116 minutes**, plus CPU admission and Mac replay separately:
3.437 and 6.503 core-seconds for the exact E100 and early endpoints.
Both execution directories totaled 13,307,760 bytes at #163 terminal.
The initial and corrected CPU import tests charged ~3.9 CPU seconds.
[Real systemd receipt](evidence/attempt2-systemd-resource.txt).
