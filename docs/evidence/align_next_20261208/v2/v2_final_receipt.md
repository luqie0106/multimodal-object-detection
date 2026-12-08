# RPSB-v2 final receipts

Read from completed tx artifacts, without rerunning experiments. H600 NMS=0.7 mAP50–95 (%); diagnostic only.

| Arm | Real | Off | Zero | Shuffle | exit / updates / archive |
|---|---:|---:|---:|---:|---|
| C0 | 54.9043 | — | — | — | 0 / 1000 / True |
| B0 | 54.8456 | 54.8011 | 54.8900 | 54.8060 | 0 / 1000 / True |
| B1 | 54.9011 | 55.0630 | 54.9707 | 54.9078 | 0 / 1000 / True |
| B2 | 55.0076 | 54.9455 | 55.1609 | 54.9183 | 0 / 1000 / True |
| B3 | 55.0219 | 54.9298 | 54.9961 | 54.9843 | 0 / 1000 / True |
| B4 | 55.1893 | 55.2295 | 55.1477 | 55.1526 | 0 / 1000 / True |
| B5 | 54.9911 | 54.9026 | 55.0510 | 54.9652 | 0 / 1000 / True |
| X1 | 54.8966 | 54.9993 | 54.9546 | 54.9342 | 0 / 1000 / True |

X1 actually ran `X-floor-softsign-softmax` (B3 gate + B4 offset), not the uniform-sampling component. B5 and X1 both completed training, export, scoring and archive. Pipeline exit 0 at 17:53:39 +0800.

Within-arm real-versus-off/zero/shuffle confidence intervals and all original candidate hashes are retained in `v2_final_receipt.json`. Point-based component selection is historical; it does not establish a causal IR gain or formal long-training admission.
