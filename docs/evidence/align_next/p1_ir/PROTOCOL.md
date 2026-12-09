# P1 IR semantic increment probe

Status: protocol frozen; CPU data preparation pending on tx; no feature extraction or probe fitting has started.

## Question and boundary

Test whether real IR adds linearly readable target/background or 12-class information to RGB regions when both modalities use the same frozen DINOv3 trunk. The evidence is limited to this frozen representation, ROI protocol and Train1400 scene folds. It cannot close the trainable IR, independent IR detector or joint fine-tuning routes.

All images and labels come from `.e02-split/multimodal_train_70.txt` and `datasets/Train2000`. The reviewed `runs/val/mmd-r4a-scene-reviewed.json` scene assignments define groups. Exact duplicate RGB or IR files merge their scene groups before splitting. The held-out filename list is read only to check split overlap; no H600 or Test1000 image, label or prediction is used. Partly out-of-frame boxes are clipped to the image boundary; boxes with no visible area are dropped, and both counts are retained with the source label hashes.

The feature source is only the `backbone.dinov3` portion of the existing, recipe-hash-verified `weights/pretrained/deimv2/deimv2_dinov3_x_coco.safetensors` checkpoint. This is a COCO-pretrained DEIMv2 DINOv3 detector checkpoint, not a claim that the file is an untouched DINOv3 self-supervised release. The detector head, STA/FPN, convolutions, norms, MMD checkpoints and RPSB-trained IR weights are excluded. The DINOv3 trunk is frozen, and its pretrained RGB patch embedding processes both RGB and IR. No state trained on MMD labels enters the features.

## Frozen protocol

- Five deterministic `GroupKFold` folds hold out complete reviewed scene groups. Fit-time scaling is trained separately inside each fold. Every image receives one fixed IR-shuffle donor from a different scene in the same outer fold, preventing a validation IR image from entering that fold's training features.
- Resize both modalities to 1024×1024, convert to RGB unit range and apply ImageNet normalization. Use the same three intermediate DINOv3 taps for both modalities and mean their 3×3 ROI samples after correcting coordinates to patch centers.
- Compare RGB, IR, RGB+real IR, RGB+cross-scene-shuffled IR, RGB+raw-black IR, and an equal-parameter RGB control formed from ROI RGB and full-image global RGB DINO features. The fused and capacity-control vectors have the same coefficient count. Zero IR means raw unit-range black followed by ImageNet normalization.
- Binary object/background probes use fixed, size-matched random regions, one per positive up to ten per image, rejected when IoU with any GT is at least 0.05. Any background size clamp is counted. 12-class probes use GT regions only.
- Fit `StandardScaler` on each training fold, followed by fixed L2 `SGDClassifier(loss=log_loss, alpha=1e-4, max_iter=500, tol=1e-3, class_weight=balanced)`. Retain `n_iter_` and `ConvergenceWarning` for every fit; a non-converged primary fit blocks a negative conclusion. Report only out-of-fold results. Binary metrics are ROC-AUC and balanced accuracy; class metrics are macro accuracy and macro F1.
- Define RGB-difficult GT regions from the bottom quartile of the held-out RGB-only OOF maximum class probability. Define small objects as square-root box area below 32 px after the 1024 square resize. Repeat GT-class probes at 1.0×, 1.25× and 1.5× centered box expansion to expose crop sensitivity.
- Use 1000 paired scene-cluster bootstrap draws for confidence intervals. Report real-minus-shuffle, real-minus-RGB, real-minus-zero and real-minus-equal-parameter-RGB contrasts.

## Decision rule

A probe signal requires a positive 95% scene-bootstrap lower bound for real-minus-shuffle in at least one primary task (12-class macro accuracy or object/background ROC-AUC), with the corresponding small-object point delta non-negative. P2 also requires positive point deltas on that same task versus RGB-only and the equal-parameter RGB control. A positive real-minus-shuffle result alone does not establish an IR increment. A confidence interval containing zero is inconclusive, not statistical equivalence.

A negative result bounds this frozen COCO-pretrained DINOv3 linear ROI probe only. P0-B found reliable local target matches for 28.5% of tested boxes and only 37% reliable global matches in the 6d family; spatially incorrect crops remain a plausible source of false negatives. The expanded-box sensitivity results must accompany any negative interpretation.

## Resource and output contract

Run the CPU preparation and feature extraction on tx only. Output directory: `runs/research/align_next_p1_20261208/`. Feature extraction uses BF16 autocast, counts model loading, zero control, feature save and CUDA release in the GPU wall time, and stops at a 900-second GPU cap. An eight-image pilot estimates the remaining time before full extraction. CPU fitting starts only after CUDA cache release and a recorded post-release GPU memory check below 1024 MiB.

The full `plan.json`, sample geometry, feature arrays and OOF prediction arrays stay in the ignored tx run directory. Git delivery contains this protocol and a compact result/resource/hash receipt only.
