# OWLv2 fixed standalone addition to modern P2E2 / P13E2

## Exact experiment

CPU-only replay of the already sealed #148 OWLv2 ID/hflip H600 bank: 600 images and 173,585 candidate rows. No new detector execution, training, Test1000 activity or changes to the production parent. The modern 27-stream diagnostic A roster keeps L/B and H2 E10 in the former C3 slot. The only new stream is OWLv2 at fixed ×2; there is no VP12 stream. The earlier legacy 25-stream `REF/O/V/OV` factorial asked a different question and was not rerun. Both A references reproduced exactly in preflight.

| Pool | A mAP50–95 (%) | +OWL mAP50–95 (%) | Δ pp | 145 new images Δ pp | Paired scene interval, pp |
|---|---:|---:|---:|---:|---:|
| P2E2 | 60.663975 | 60.718765 | +0.054791 | −0.075640 | [−0.079884, +0.234200] |
| P13E2 | 60.707822 | 60.775466 | +0.067644 | −0.041098 | [−0.104212, +0.213726] |

Single-model mAP50–95: **16.759625%**. Both pools use the same H600 images; this is weak positive evidence across two configurations, not independent replication or an expected online lift.

## Which new detections transferred?

| IoU | Raw additions for old any-class geometry gaps | Same target survives as new TP, P2E2 / P13E2 | All new/lost TP, P2E2 | All new/lost TP, P13E2 |
|---|---:|---:|---:|---:|
| .50 | 0 | 0 / 0 | 0 / 0 | 0 / 3 |
| .75 | 5 | 1 / 1 | 9 / 4 | 12 / 4 |
| .85 | 16 | 3 / 2 | 12 / 9 | 11 / 7 |
| .90 | 12 | 2 / 2 | 10 / 6 | 9 / 6 |
| .95 | 5 | 0 / 0 | 5 / 6 | 3 / 3 |

**Decision:** preserve OWL as weak-positive auxiliary evidence. Its novel detections show limited strict-localization transfer, no .50 new target, and declines on the 145 novel images. Do not promote or re-run on this evidence alone.

Formal aggregate receipt SHA-256 `9571d9df809b253fbe0e4fb41fcabb754a21133a02aa917bffd8f11983b86ff7` ([aggregate](AGGREGATE.json)); CPU 207.94 s, peak RSS 2.42 GiB. This branch contains no images, row-level detections, labels, or weights.
