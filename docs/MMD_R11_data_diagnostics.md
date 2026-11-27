# R11 Train2000 multimodal data diagnostics

## Scope and decision

Read-only CPU audit of a deterministic 32-image sample from the official `Train2000.zip`. The archive was opened in place; no image was extracted, labels were not changed, no model was run, and no Test1000 path was read. The diagnostic uses OpenCV decode flags from `ultralytics/data/multimodal.py` and the exact existing depth conversion. Selection is a fixed-seed shuffle followed by 32 equally spaced quantile positions (seed `11027`).

**Decision:** keep the current loader and labels unchanged for this round. The sample confirms substantial precision loss when uint16 depth is reduced to its high byte, which warrants a separate, controlled depth-representation experiment if the project elects to test depth again. It does not establish that this loss caused a score change. The edge comparison is too weak and boundary-limited to justify a registration correction. These observations do not reverse the mixed R5-A evidence for early fusion or establish label noise.

## Loader behavior checked

The audited implementation is [`ultralytics/data/multimodal.py`](../ultralytics/data/multimodal.py). The seven-channel order is visible BGR, infrared BGR, then one grayscale depth plane. Visible and infrared use `cv2.IMREAD_COLOR`; depth uses `cv2.IMREAD_UNCHANGED`, converts multichannel depth to grayscale, shifts uint16 values right by eight bits, then casts to uint8. `YOLO3ModalDataset` uses this shared reader before resizing the concatenated channels.

## Sample results

| Check | Result on the fixed sample |
|---|---|
| Common visible / infrared / depth inputs | 32 / 32 / 32 |
| Resolution | 30 images at 1920×1080; 2 at 640×360 |
| Cross-modality dimensions | 0 mismatches |
| Visible and IR source mode | RGB in 32/32 each; project loader turns each into 3-channel BGR |
| IR channels byte-identical after loader decode | 2/32; most files have differing channel planes, so the sampled files are not uniformly stored as replicated grayscale |
| Depth source mode | 30 I;16 and 2 RGB |
| Actual depth loader path | 30 use `uint16 >> 8`; 2 uint8 depth planes are unchanged after grayscale conversion |
| Depth range / zero and saturation | Mean post-loader zero fraction 28.4%; mean value-255 fraction 0.034% |
| Quantization | Summed per-image unique-level collapse is 425,669 levels across the 30 uint16 files; this is a sum of per-image cardinality reductions, not a pixel count |
| GT box side `sqrt(width × height)` | Median 85.2 px; p10 34.9 px; minimum 13.0 px |

The depth loader changes the sampled uint16 values before model input: only the upper eight bits remain. On a representative sample `000943.png`, OpenCV decodes uint16 depth with 15,691 distinct source levels; after the existing conversion there are 71 levels. This is a direct measurement of representation loss, not evidence that the removed lower bits carry useful object information. The loader does not impute zero depth; zero remains zero. The sampled saturation rate after conversion is low, so the observed reduction is primarily quantization rather than clipping at 255.

The low-light slice is defined in advance as the bottom quartile of per-image RGB grayscale mean within this fixed sample (cutoff 103.00 on the 0–255 scale). It contains eight images: `000943.png`, `000758.png`, `000764.png`, `000004_036_00000082.png`, `hehe_111_000002_003_00000001.png`, `001119.png`, `002687.png`, and `000105.png`. This is a descriptive sample-local bucket, not a calibrated illumination threshold for the full dataset.

## Spatial-edge probe

For each image with matching dimensions, the script forms a simple gradient-edge map per modality and searches translations up to ±4 source pixels using normalized overlap correlation. Over 96 modality pairs, median selected shift magnitude is 4.47 px (p10 0; p90 5.66 px), median shift divided by the smallest labeled box side in that image is 0.073, and 78% of best shifts touch the search boundary. Best-match correlation is weak (median 0.146). For example, in low-light `000943.png`, RGB/IR and RGB/depth best scores are only 0.171 and 0.104, with the RGB/IR optimum at the ±4-pixel boundary.

These statistics show that this edge-only probe often cannot identify a stable translation. The search is intentionally small and the result is descriptive: it is **not** a registration-error measurement, a ground-truth alignment test, or proof of a modality shift. No image was warped or registered. The full per-pair results are in `edge_shift.csv`.

## How this fits prior evidence

The previous R5-A E300 review identifies A2 (RGB+IR) as the positive-direction multimodal result and A4 (RGB+IR+depth) as the negative-direction three-modality comparison; it also reports substantial scene and rare-class variation. I read the original analysis in [`MMD_R5A_complete_review_codex.md`](MMD_R5A_complete_review_codex.md) and [`MMD_R5A_complete_review_claude.md`](MMD_R5A_complete_review_claude.md), plus the raw scene aggregate [`scene-e/comparison.json`](../runs/val/mmd-r5a-r6/job-20261125-124253/score/scene-e/comparison.json). In that raw file, A2 has positive and negative scene-group deltas: the largest positive group is `000127` (4 images), while the most negative is `hehe_81_00000050` (1 image). These tiny group extremes illustrate instability; they are not examples proving an IR mechanism. No R5-A prediction cache was rescored.

The available raw cross-detector geometry diagnostic [`d5_geometry_consistency.json`](../runs/val/mmd-r10-cpu/d5_geometry_consistency.json), described in [`MMD_R10_independent_research_claude.md`](MMD_R10_independent_research_claude.md) and [`MMD_R10_independent_research.md`](MMD_R10_independent_research.md), reports 3,220 GTs hit by all four detector families. On that selected subset, mean pairwise detector-box IoU is about 0.85–0.87, while each detector’s mean IoU to GT is about 0.81–0.83. This supports a shared-error question worth investigating, but it does not prove labels are wrong: all-four-hit selection, shared training data, and detector behavior are alternative explanations. The present pixel audit cannot resolve those alternatives.

## Reproduction and evidence

The executable is [`r11_multimodal_diagnostics.py`](../r11_multimodal_diagnostics.py); focused CPU tests are in [`tests/test_r11_multimodal_diagnostics.py`](../tests/test_r11_multimodal_diagnostics.py). The 6 unit tests passed under `/Users/hualaiwu/.conda/envs/fusion/bin/python`.

Raw outputs are in [`runs/val/mmd-r11-data/`](../runs/val/mmd-r11-data/): `sample_manifest.csv`, `per_image.json`, `edge_shift.csv`, `summary.json`, `config.json`, separate stdout/stderr, `exit_code.txt`, and `run_manifest.json`. The run manifest stores SHA-256 digests for the script, input archive (in `config.json` and `summary.json`), and every raw output, as well as the command and exit status. Per-file archive-member hashes are recorded in `per_image.json`.
