# R10 YOLO26 raw audit and CPU fusion replay

## Scope and source of evidence

This is a local H600 audit of the completed R8 YOLO26s RGB fine-tune and a fixed CPU replay against the frozen F1 and R9B enhanced w4 predictions. H600 is a historically reused, exploratory holdout; the reported numbers are not a fresh generalization estimate and are not a live leaderboard score. No inference, training, dataset download, or parameter search was run.

## R8 run and raw branch

| Field | Recorded value |
|---|---|
| Run | `mmd-r8-yolo26-20261126-180528-train` |
| Training state / exit | Completed, 150/150 epochs; R8 Night queue success; exit `0` |
| Fixed split | 1,400 train / 600 validation |
| Checkpoint SHA-256 | `52425cc9169c8ac813a15e4779e2d1a12c565ce813a0cca91ae2350344e7c80f` |
| Initial weights SHA-256 | `646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b` |
| Training completion | 13,360 optimizer updates; 14,615.7 seconds; epoch 150 E2E weights o2m=0.1 / o2o=0.9 |
| Training config | RGB YOLO26s; 150 epochs, 1024 px, batch 4, AdamW, lr0 0.000625, AMP, last checkpoint at registered epoch 150; initial asset [`yolo26s.pt`](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt) |
| Raw prediction branch | `Detect.one2many`, NMS on; H600, imgsz 1024, conf 0.001, IoU 0.70, max_det 1000, batch 1, rect, FP32 |
| Candidate cache | `runs/val/mmd-r8-night/job-20261126-180528/yolo26-candidates/candidates.json.gz`; SHA-256 `12079ee102a06f12a842e3c9c30dd196e9f847c22c5e657d347302b79aabe6ef` |

The initial-weight URL recorded in local provenance is `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt`. The provenance records official YOLO26s COCO weights with same-scale O365v1 lineage; this is recorded initialization information, not a new pretraining-origin investigation.

R8 completion and the candidate report agree on the checkpoint digest, 600-image manifest, one-to-many head, and candidate digest. The registered model was the official R8 controlled fine-tune recipe; it is not represented as Ultralytics’ official COCO training recipe. The original checkpoint provenance states its parent was `yolo26s-objv1-150.pt` and training data was the Ultralytics COCO YAML.

## Raw YOLO26 score

The metric is the local competition scorer: 12 classes, mean AP over IoU .50:.05:.95, with the submission top-100 cap. Raw YOLO26 is below frozen F1 on H600.

| Model | mAP50-95 | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|
| Frozen F1 | 0.498449 | 0.744142 | 0.545021 | 0.174653 | 0.059172 |
| YOLO26 one2many | 0.460635 | 0.721944 | 0.487960 | 0.153596 | 0.042332 |

| Class | YOLO26 AP50-95 | YOLO26 AP95 |
|---|---:|---:|
| person | 0.453294 | 0.020798 |
| boat | 0.448357 | 0.041104 |
| animal | 0.497824 | 0.019227 |
| seat | 0.679622 | 0.223444 |
| sign | 0.386101 | 0.023729 |
| bicycle | 0.381972 | 0.005406 |
| car | 0.474754 | 0.019673 |
| ball | 0.196390 | 0.000000 |
| light | 0.421751 | 0.024482 |
| garbage can | 0.466938 | 0.085561 |
| uav | 0.530552 | 0.019802 |
| tricycle | 0.590063 | 0.024752 |

The raw score was recomputed from the transferred candidate cache and matched the original R8 evaluator output within 1e-7. The cache has 24,297 boxes across 600 images; its report records a passed mapping audit.

## Fixed CPU fusion results

WBF IoU is 0.75. All scores below are the same 12-class scorer on the same H600 labels. Delta is mAP50-95 in percentage points versus F1. Delete-only cases renormalize surviving YOLO view weights to the original total 11. Group replacements drop the named views and give YOLO26 the removed views’ exact total weight, holding the YOLO weight budget at 11. Historical add cases keep their original unnormalized weights.

| Case | mAP50-95 | Δ pp vs F1 | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---:|---:|---:|---:|
| F1 | 0.498449 | +0.0000 | 0.744142 | 0.545021 | 0.174653 | 0.059172 |
| YOLO26 | 0.460635 | -3.7814 | 0.721944 | 0.487960 | 0.153596 | 0.042332 |
| F1+YOLO26-historical-w0.5 | 0.500733 | +0.2285 | 0.744987 | 0.553509 | 0.173125 | 0.058089 |
| F1+YOLO26-historical-w1 | 0.499679 | +0.1230 | 0.743883 | 0.553480 | 0.172293 | 0.057834 |
| F1+YOLO26-normalized-w1 | 0.499679 | +0.1230 | 0.743883 | 0.553480 | 0.172293 | 0.057834 |
| F1-replace-r0-slot-with-YOLO26 | 0.499335 | +0.0887 | 0.745893 | 0.544051 | 0.173445 | 0.062284 |
| F1-delete-R0_view | 0.496010 | -0.2438 | 0.742203 | 0.540734 | 0.170332 | 0.059575 |
| F1-replace-R0_view-with-YOLO26 | 0.499335 | +0.0887 | 0.745893 | 0.544051 | 0.173445 | 0.062284 |
| F1-delete-B_views | 0.494678 | -0.3770 | 0.743056 | 0.538088 | 0.160514 | 0.060285 |
| F1-replace-B_views-with-YOLO26 | 0.498938 | +0.0490 | 0.746695 | 0.547373 | 0.167064 | 0.059405 |
| F1-delete-B2Long_views | 0.495453 | -0.2996 | 0.742574 | 0.546111 | 0.166400 | 0.056789 |
| F1-replace-B2Long_views-with-YOLO26 | 0.499060 | +0.0611 | 0.746249 | 0.551590 | 0.165001 | 0.057379 |
| F1-delete-R1_TTA_subset | 0.494673 | -0.3775 | 0.740070 | 0.536604 | 0.165601 | 0.059339 |
| F1-replace-R1_TTA_subset-with-YOLO26 | 0.502405 | +0.3957 | 0.744311 | 0.553209 | 0.173550 | 0.058557 |
| R9B-enhanced-w4 | 0.529839 | +3.1391 | 0.777664 | 0.576272 | 0.205966 | 0.059834 |
| R9B-enhanced-w4+YOLO26-normalized-w1 | 0.529966 | +3.1518 | 0.779126 | 0.576197 | 0.198648 | 0.063207 |
| R9B-delete-R0_view | 0.526218 | +2.7769 | 0.776292 | 0.573506 | 0.193005 | 0.060497 |
| R9B-replace-R0_view-with-YOLO26 | 0.528195 | +2.9746 | 0.778816 | 0.569298 | 0.195826 | 0.058920 |
| R9B-delete-B_views | 0.524778 | +2.6330 | 0.775048 | 0.569246 | 0.189484 | 0.061792 |
| R9B-replace-B_views-with-YOLO26 | 0.527932 | +2.9483 | 0.778224 | 0.574176 | 0.192187 | 0.062300 |
| R9B-delete-B2Long_views | 0.525937 | +2.7488 | 0.775634 | 0.574539 | 0.190719 | 0.058769 |
| R9B-replace-B2Long_views-with-YOLO26 | 0.528029 | +2.9581 | 0.779357 | 0.570002 | 0.189554 | 0.061574 |
| R9B-delete-R1_TTA_subset | 0.527043 | +2.8594 | 0.776774 | 0.570429 | 0.205014 | 0.059784 |
| R9B-replace-R1_TTA_subset-with-YOLO26 | 0.529306 | +3.0857 | 0.779241 | 0.567472 | 0.197995 | 0.063614 |

### Frozen member groups used for controlled replacement

- `R0_view`: `r0_1024`, weight 1.
- `B_views`: `b1152` and `b1024_flip`, weights 1 + 1.
- `B2Long_views`: `b2long_1024` and `b2long_1280`, weights 1 + 1.
- `R1_TTA_subset`: `r1_1280_flip` and `r1_1536`, weights 1 + 1. The `r1_1280` anchor remains.
- R9B enhanced is rebuilt from frozen F1 views plus RT-DETR candidates after class-aware NMS at IoU .70, with RT weight fixed at 4. The normalized YOLO26 addition keeps the YOLO total at 11 and RT-DETR at 4.

### Reading the result

YOLO26 is complementary enough to improve some F1 replays, but simple addition yields only +0.2285 pp at weight 0.5 and +0.1230 pp at weight 1. Replacing the paired R1 TTA subset with YOLO26 at the same combined weight 2 scores 0.502405 (+0.3957 pp versus F1); deleting those two views alone scores 0.494673, so replacement exceeds the matched deletion control by 0.7732 pp. This is the best F1 controlled replacement; a 200-draw paired scene bootstrap was run for it against both F1 and the matched deletion case.

R9B enhanced w4 scores 0.529839. Adding YOLO26 at the normalized fixed budget reaches 0.529966, only +0.0127 pp; AP90 falls by 0.7318 pp and all tested group replacements score below the enhanced baseline. This is too small and mixed to justify further search.

## Replay integrity and limitations

Before scoring any R10 comparison, the research WBF backend reproduced both frozen anchors exactly at reported mAP50-95: F1 0.4984485991 and R9B enhanced w4 0.5298393701, within 1e-7. It uses a pinned copy of upstream `Weighted-Boxes-Fusion` with the Numba import removed and the upstream NumPy vector matcher retained. The production fusion implementation was not changed. The original result JSON files remain byte-for-byte unchanged; their stale descriptive `fusion_protocol` text is corrected by `runs/val/r10-yolo26-cpu/metadata_correction.json` (SHA-256 `bd331741f06c6e56abfd21338ae9dd1284b43b180221401e1d8c432126c85d78`).

Best-only predictions for F1, R1 TTA delete-only, and the matched YOLO26 replacement are saved in `runs/val/r10-yolo26-cpu/predictions-best.json.gz` (SHA-256 `766dcc2c0d1742d91d2dc2448c629151dd329a12de0faa4a3e00a4ea7fbb3d73`) for paired scene uncertainty analysis. The bootstrap has 200 draws over 364 reviewed scenes, fixed 12 classes, and seed 20261124. Intervals are conditional scene-sampling uncertainty, not training-seed uncertainty; there is no selection or multiplicity correction.

R8 `results.csv` is present locally: it contains 150 sequential rows with finite values, median epoch interval 97.18 seconds (range 96.10–112.00), and recorded elapsed total 14,615.7 seconds. First and last train losses were box 1.65166 → 0.92493 and cls 5.09597 → 0.41152; final LR was 1.0375e-5. The completion marker, R8 inspector output, and candidate report agree on the checkpoint SHA. The checkpoint file and independent `args.yaml` are not local, so this audit does not independently load checkpoint tensors. The Windows training-stage logs and process telemetry are also missing. Exact pull command for these absent files:

```sh
python3 sync_windows.py pull \
  --file runs/rgbdt/mmd-r8-yolo26-20261126-180528-train/args.yaml \
  --file runs/val/mmd-r8-night/job-20261126-180528/yolo26-train-attempt-1/stdout.log \
  --file runs/val/mmd-r8-night/job-20261126-180528/yolo26-train-attempt-1/stderr.log \
  --file runs/val/mmd-r8-night/job-20261126-180528/yolo26-train-attempt-1/exit_code.txt \
  --file runs/val/mmd-r8-night/job-20261126-180528/yolo26-train-attempt-1/process.json
```

### Key evidence hashes

| Artifact | SHA-256 |
|---|---|
| R8 complete comparison | `b03f4a68ea8b5bb9b0414b75ed9e42cbb1456ef20b01517085782698b90f3ed0` |
| Raw candidate report | `e1ef93cc54f8c75f92a57f59f1cff858221c15b88e03389f9d2f21d9dab266d9` |
| R8 recipe JSON | `d6795eb73e1756fff37b66f77ec1a50c74827bf7939abb6ad77f297575f5e611` |
| R8 trainer source | `ce7042e862f0eee627d6585cafe222fc25c22573c30db469dedc7a3c773cb78b` |
| R10 runner | `4efc9763863a10a68df6c68a87bcaf70634f1972c7ec35401c08ad54bac36fe2` |
| WBF research copy | `903a8a6183f6469cf0e83bdbf786efbb76f1379eb272d43a336b077e251bab5e` |
| Best-only predictions | `766dcc2c0d1742d91d2dc2448c629151dd329a12de0faa4a3e00a4ea7fbb3d73` |
| Targeted statistics | `78bb0959dfe620a623067e371a637a112d8e40c6fb2403f669b7c1fb73a3618c` |
| R10 audit snapshot | `662b47cc8e30d5f9c63de805065c1a6345aadd210c5132e28ed2ab48824aae36` |


## Targeted paired uncertainty and coverage

The selected paired TTA replacement is promising against the deletion control, but remains uncertain against F1 itself:

| Pairing | mAP50-95 Δ pp | Paired 95% scene interval | AP75 Δ pp (95% interval) | AP90 Δ pp | AP95 Δ pp |
|---|---:|---:|---:|---:|---:|
| Replace the R1 TTA pair vs F1 | +0.3957 | [-0.2818, +0.7388] | +0.8188 [-0.3868, +1.6668] | -0.1103 | -0.0616 |
| Replace the R1 TTA pair vs delete-only | +0.7732 | [+0.3030, +1.2782] | +1.6604 [+0.3635, +2.4606] | +0.7950 | -0.0783 |

The fixed nine-class macro AP delta versus F1 is +0.3151 pp (95% interval [-0.0235, +0.6292]); versus delete-only it is +0.6505 pp (95% interval [+0.4256, +0.8838]). No bootstrap draw lacked a class. The all-12-class mAP interval against F1 crosses zero, so this remains a follow-up candidate rather than a demonstrated F1 replacement.

A source-bounded, one-to-one coverage check (each candidate top-100; RT raw-300 after class-aware NMS .70; 4,028 GT boxes) found 80 YOLO26-exclusive GT matches at IoU .75 relative to the union of F1 and RT outputs, and 106 at IoU .90. This is coverage only, not union AP or causal attribution; some exclusive matches are already captured by enhanced fused geometry.

The results were produced by `r10_yolo26_cpu.py` (full replay exit 0; best-only replay exit 0) and the targeted statistics runner (exit 0). The frozen-anchor replay parity is exact to the saved metric precision. The CPU research WBF copy is based on upstream blob `fabf0cff04f97abc72e19be449bdaf0f29024889`; its SHA-256 is `903a8a6183f6469cf0e83bdbf786efbb76f1379eb272d43a336b077e251bab5e`. Best-only prediction cache SHA-256 is `766dcc2c0d1742d91d2dc2448c629151dd329a12de0faa4a3e00a4ea7fbb3d73`; statistics output is `runs/val/r10-yolo26-cpu/statistics.json`.

The original replay JSONs are preserved. A few emitted protocol-description strings were stale; `runs/val/r10-yolo26-cpu/metadata_correction.json` pins their original hashes and states the actual member-level RT-NMS/fixed-budget execution. Scores and statistics are unchanged.
