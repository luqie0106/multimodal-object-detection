# Co-DINO Swin-L epoch 6: fixed mature-pool replay recovered

**MATURE_COMPLETE**, Dec 18 17:57:54 Beijing, service terminal exit 0,
MainPID 0. This closes only the blocked mature scoring part of the existing
[E6 report](E6_RESULT.md). Original standalone H600 result remains
31.628806%. Both historical REF prediction banks matched every row of
every image and re-scored to exactly the frozen mAP. One CPU-only run;
no re-export, fit, sweep, changed threshold, queue/GPU changes or Test1000.

## Fixed H600 results

mAP and AP columns are percentages; delta and paired limits are percentage
points. Intervals are nominal scene-paired 95% (364 scenes, 600 fixed
draws), not a multiplicity-adjusted or independent confirmation.

| Pool and arm | mAP50–95 | Δ vs REF | Paired 95% | Positive folds | AP50 | AP75 | AP90 | AP95 |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| P2E2 exact REF | 60.37647 | — | — | — | 85.17479 | 65.50160 | 28.81901 | 9.83327 |
| P2E2 replace C3 ×4 | 60.59794 | +0.22148 | [−0.02003, +0.48183] | 3/5 | 85.36491 | 65.64303 | 29.05144 | 9.87686 |
| P2E2 retain C3, append Swin-L ×2 | 60.50502 | +0.12855 | [+0.00328, +0.24541] | 4/5 | 85.26440 | 65.38317 | 28.90736 | 9.84111 |
| P13E2 exact REF | 60.46408 | — | — | — | 85.17716 | 66.15723 | 28.54931 | 9.87161 |
| P13E2 replace C3 ×4 | 60.48770 | +0.02362 | [−0.24669, +0.26452] | 4/5 | 85.20999 | 65.73836 | 28.68035 | 9.95086 |
| P13E2 retain C3, append Swin-L ×2 | 60.51336 | +0.04928 | [−0.02414, +0.16367] | 3/5 | 85.19162 | 66.23283 | 28.56511 | 9.86208 |

| Pool and arm | AP90 GT gains/losses | AP95 GT gains/losses |
|---|---:|---:|
| P2E2 replace | 66 / 53 | 46 / 39 |
| P2E2 append | 27 / 17 | 22 / 15 |
| P13E2 replace | 64 / 49 | 41 / 25 |
| P13E2 append | 16 / 15 | 13 / 11 |

Only the P2E2 append interval excludes zero, marginally. Its gain with C3
unchanged rules out removal of C3 as its explanation. It still mixes
candidate information, geometry, ranking and WBF normalization, and the
two pools reuse the same H600 scenes. Positive movement does not establish
that a new unique Swin-L box caused it. Observed gain is much smaller in
P13E2, and the swap effect is not robust across the two pools. In
particular, strict-match gains do not alone determine macro AP at the
extreme IoU threshold. This is enough not to discard the detector solely
on its weak native endpoint, not evidence for an automatic long run or a
production change. No best arm is selected from this replay.

## Frozen candidate and operational checks

- `REPLACE_C3`: same WBF input slot ×4, 25 sources, total 38.5/42.5.
  Original R6/R7 witnesses, head, bypass definitions and scoring unchanged.
- `ADD2`: the existing ECDet2 cross-family append convention for the
  exact two parent recipes, not a new optimized dose. Keep C3 and all
  other 25 streams; append one Swin-L stream at ×2, total 40.5/44.5. No
  extra witness, bypass or learned credit. Ordinary WBF mass
  normalization remains in effect; downstream selection and cutoffs
  unchanged. This is mature pre-SAM scoring only.
- Same sealed E6 BF16 RGB output hash and native geometry; historical
  post-Soft-NMS bank, **not** raw pre-Soft-NMS Top300. 101,190 legal
  positive-area rows after .001 threshold, 78,773 after original
  first-stage NMS70. The per-image cap 100 is on scored **final outputs**,
  not on this imported candidate bank. No reordering of archived input.
  All four arms retained 60,000 final rows.
- Historical versions on the CPU interpreter verified: NumPy1.26.4,
  sklearn1.7.2, ensemble-boxes1.0.11, numba0.67.0, scipy1.15.3,
  joblib1.6.0. Original wrong-interpreter receipt retained. Both exact
  REF source digests, original C3 bank digest and sealed E6 inference
  digest recorded in [full terminal receipt](E6_MATURE_RECEIPT.json).
  The terminal receipt contains aggregate AP, paired intervals, fold
  results, per-class AP, match changes and new output hashes; the actual
  raw candidates and AP ledgers remain on TX.

Initial shared global CPU PSI guard delayed execution. The owner approved
a task-specific substitute solely for that CPU predicate. Three 4s samples
before start measured CPU6 busy 1.00/1.50/1.25% and its sibling 14 busy
0/0.249/0%; original memory/IO and peer-reservation gates stayed intact.
An untouched global guard still governed other work. Previous waiting
unit ended with no scoring started; the replacement kept the original
absolute wall deadline. CPU6 only, nice19, idle I/O, 4GiB hard cap and
no swap; no CUDA access. Fit service B was never paused or changed.
B's before-sidecar 650→800 measured 0.85554s/update; 11 complete
overlapping 50-step observations during scoring were 0.87798–0.89608s
(median 0.88816), none at the 12% guard line. These non-randomized
observations do not prove no throughput effect. The largest initial
transient IO-full PSI was 1.33%, not persistent; there was zero actual
scorer pause.

Strict scored child: 495.918 CPU s, 496.642 wall s. Entire final systemd
service: 498.313 CPU s (8.305 core-min) and 511.262 wall s; earlier
waiting instance sampled at 0.128 CPU s (up to its own final stop).
Total elapsed from the first persistent waiting unit was about 12m09s,
inside the original 30-minute deadline. Scoring cgroup peak RAM
2,522,247,168 bytes (2.349 GiB), zero swap/GPU. Other service remained
active when this unit terminated. Original E6 result/weights/bank,
historical assets, main and FIFO remain unchanged.
