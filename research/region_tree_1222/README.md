# Independent unseeded image components: B192, CPU
This tests whether extrema of visible pixel intensity produce independent object boxes. No existing boxes, annotations or segmentation network were fed to the proposal generator. Unlike the prior coarse semantic token graph and chromatic sliding windows, this is a 1024×576 grayscale connected component tree (MSER). No models were trained, and neither H600 nor production was used.

192 distinct B700 scenes, 1,517 annotated objects. The old three A-trained detectors jointly lacked any IoU .50 box on 34 objects. Hash-selected scenes and fixed detector settings, no sweeps. Independent extremal proposals were generated for all images first; T took the top 100 after suppressing nested duplicates. R preserved T's score, size and same-image center set before minimal in-frame translation, breaking each size–center pairing. C used the next independently selected scene. Count/rank cap matched in all arms: 440,680 accepted component rectangles before suppression, 18,854 per arm after capping and matching counts.

| Stage or metric | True components | Same-image permutation | Cross-scene |
|---|---:|---:|---:|
| Geometry on the 34 strict missing objects, IoU .50 | 3 | 3 | 0 |
| Geometry on those objects, IoU .75 | 1 | 0 | 0 |
| Correct-class matched TP on those objects, .50 | 1 | 1 | 0 |
| Correct-class matched TP on those objects, .75 or higher | 0 | 0 | 0 |
| Standalone B192 diagnostic 12-class mAP50–95 (%) | 0.87068 | 0.31644 | 0.00028 |

The score is a real E05 readout, **not** held-out generalization: the frozen Mask V2 E5 class head saw Train1400, including these images. Its unaltered native RPN/reference scored 23.76915%. The scoring detector retained each component rectangle, without an extra box regressor or any class remap. Post-classification, T alone matched one animal on the 34 (.50); R instead matched one sign. Looking at old geometry **at each threshold separately**, T retains one ball at .75 and one sign at .90 beyond both controls and native E5, not new completely missing targets or mature-pool TP. This thin evidence does not justify a GPU job or a production package; the component-to-geometry effect is real but mostly on already-covered objects.

Reproduce in fusion from the MMD project root on TX, CUDA hidden, one low-priority CPU thread: `probe.py blind`, `probe.py score`, `recognize.py detect`, `recognize.py score`, `identities.py`. Recognition loaded the pinned E5 model and ran all arms through the same image features; 192/192 sealed output shards were independently reopened and hashes checked. Proposal CPU 57.35 s; classification CPU 819.54 s, peak RSS 1.29 GiB. Raw rows, seal and incident logs remain on the internal NVMe under `truncation-1222/regions`; two early attempts at the optional identity scorer failed on import/line break, then ident03 completed without rerunning proposal extraction or inference. Code and non-identifying aggregates only in Git.
