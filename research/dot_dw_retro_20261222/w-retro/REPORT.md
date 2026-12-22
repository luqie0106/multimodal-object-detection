# W retrospective: strict same-class geometry versus actual retained TP

#335 W-T and #336 W-S: frozen Train1400 protocol, equal 1,400 updates per arm from E10, against ordinary E12 O. Each arm took 18m32s (T) and 18m29s (S) of R5 elapsed time, respectively including the label-blind H600 export; no reruns. W-T trains with small-target-centered axis warps, W-S rolls those warp density profiles by half a frame. Inference in both arms is unwarped. W-T−O mature mAP50–95: −0.00962/−0.14873 pp (P2E2/P13E2); S−O +0.01000/+0.02793; T−S −0.01962/−0.17667.

1,365 GT with normalized long-side-1024 area <32². Raw: either native view, before native NMS, confidence ≥.001, maximum same-class IoU, not one-to-one. Final: verified cached one-to-one assignments in each frozen mature pool. Entries are additions/losses on identical GT axes.

| Contrast | IoU | Raw small | Final small P2E2 | Final small P13E2 | Raw addition also final (P2/P13) |
|---|---:|---:|---:|---:|---:|
| T−S | .85 | 49/60 | 14/14 | 10/10 | 1/2 |
| T−S | .90 | 46/36 | 8/9 | 4/9 | 1/1 |
| T−O | .85 | 44/43 | 11/9 | 8/12 | 1/1 |
| T−O | .90 | 41/30 | 6/2 | 4/8 | 2/1 |
| S−O | .85 | 53/41 | 15/13 | 8/12 | 0/0 |
| S−O | .90 | 34/33 | 10/5 | 8/7 | 0/0 |

At .90, T−S all-size raw gains/losses 143/122, final 18/18 and 18/20. The small-target raw localization signal is real but did not turn into a positive strict final balance in either pool. The weakly positive S−O mAP argues against deforming pixels generally being necessarily harmful. T/S share density rules and dose, not per-target interpolation, scale or contextual exposure; the design cannot attribute the gap to label transport, local morphology, context, estimator ranking or deployment domain gap in isolation. Raw/final intersections are descriptively linked by GT, not evidence that a particular proposal survived fusion. Archive W; no reason here to extend or reweight it.

Audit: existing blind manifest, native candidate SHA, NPZ SHA and original GT ledger identity checked. All-size raw counts reproduced the formal scorer exactly across these comparisons. The additional matched audit took 2.51 seconds on TX CPU, no inference, replay, training, queue writes or Test1000. Only safe aggregates leave TX.
