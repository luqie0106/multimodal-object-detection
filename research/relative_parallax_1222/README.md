# RGB–IR relative displacement as ordinal depth evidence
Question: among real objects in one image, does the difference of two independently measured visible↔IR shifts carry *additional* depth-order information after accounting for class, 2D position and box size? This does not estimate a new registration, alter boxes, train a detection head or repeat P1 (which trained a detector on supplied depth ordering). A positive result would only qualify a potential independent depth cue, not establish detection gains.

Reused the archived P0-B real local matches (image/scene, object class, size and vector all checked against the source run). From 1,179 sampled objects in 363 distinct Train1400 scenes, 336 reliable matches allowed 218 same-image pairs in 87 scenes before depth checks. Real uint16 PNG depth was used, no JPEG conversion or RGB proxy. For each object we used the median of the central half-width/height region, excluding 0 and 65535, requiring at least 16 valid pixels and half the ROI valid. **78 pairs / 41 scenes** remained. Median absolute between-object shift difference (.275 x, .442 y) was below half an input pixel per axis.

A linearly regularized antisymmetric pair model was fit on four scene folds and predicted the fifth, with scenes equally weighted. O used paired class, log width/height and image position; T also used measured x/y disparity differences; S used the same two channels after within-image reassignment. All arms used the same folds, ridge constant and 18-input layout (O's final two inputs zero). Depth target is relative median sensor reading, not metric distance. No labels or thresholds were optimized to choose folds or a disparity axis. Data were evaluated on training-set scene folds; GT defines diagnostic RoIs, never proposals.

| Scene-balanced out-of-fold result | O ordinary | T true | S scrambled |
|---|---:|---:|---:|
| Depth-order concordance (78 pairs) | 65.45% | 61.79% | 61.38% |
| Mean absolute log-depth error | 0.3474 | 0.4095 | 0.3816 |
| Depth-order concordance when depth IQRs separate (52 pairs, 30 scenes) | 74.39% | 68.90% | 68.90% |
| Displacement alone (78 pairs) | – | 46.75% | 60.16% |

T−S concordance +0.41 pp (paired scene bootstrap −6.50 to +7.32), T−O −3.66 pp. In these supported real correspondences signed local displacement does not add dependable ordering. Limited coverage, lack of calibrated camera parameters, and possible matching/foreground depth noise preclude concluding IR physically lacks parallax. Seal this specific measurement; **no GPU, no new registration search, no detection claim**.

Run `probe.py` in fusion, from project root, CUDA hidden. Source receipts: the two SHA-pinned P0-B assets under `docs/evidence/align_20261208/p0b/raw/` from git `cd034565`. Aggregate JSON includes five-fold effects, intervals, and the SHA of the private on-disk scene matrix; source images and individual regions remain on TX.
