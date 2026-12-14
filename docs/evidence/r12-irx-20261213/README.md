# R12-IRX | Train1400 screening
Frozen Kiro protocol: 064fb77c8dc4425ee58f75eeb70d6fdb4d0c7a6b. Executed integration: 6941e957a4277a6b0d61a2a26bcf4bae9ce569f5. Fresh official O365→COCO initialization, not a continuation of the RGB Final50. G0 exact zero differences in logits/boxes, one successful update (included in 35,000) with nonzero IR gradient and raw/EMA deltas. BF16 on RTX 5050, Train1400 only; final EMA at 50 epochs. Train/export/pool/record all exit 0.

| H600 frozen Final EMA | mAP | AP50 | AP75 | AP90 | AP95 |
| --- | ---:| ---:| ---:| ---:| ---:|
| Real IR | 57.0991% | 83.2573% | 59.3118% | 26.7656% | 12.4664% |
| Zero IR | 57.3320% | 83.3519% | 59.9070% | 27.2621% | 12.6252% |
| Shuffled IR | 57.3620% | 83.5039% | 60.0468% | 26.6741% | 12.7483% |

Real-IR single mAP is −0.2329/−0.2628 pp versus zero/shuffled. In the frozen no-Full S0 pools, same-slot real-vs-RGB reference mAP is +0.0144/+0.1039 pp, AP90 −0.0409/−0.0111 pp, and light +0.0333/−0.1604 pp. G1 fail, G2 pass, G3 fail. Close this mechanism under the frozen protocol. The two pools are not independent datasets, and only the real arm has been evaluated in the pools, so the positive pool deltas do not isolate useful IR content. The ablations intervene at inference on the same trained model, not on its training trajectory. No Full50, Test1000, or competition production authorized/executed.

Training wall 14,474.0 s; export stage 125.5 s; CPU pools 110.2 s. Training peak reserved 5,206 MiB. Checkpoint and candidate streams retained on TX under runs/research/irx-r12-20261213a/train/; SHA and score receipt in complete.json.
