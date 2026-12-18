# Clean1400 matched-pool S0: execution and readout

## Candidate stages (official H600 scope; no scores)

| Accepted FIFO stage | Actual terminal | Candidate identities | GPU held | CPU time | Dispatch wall | Max first-32 reserved | Export directory |
|---|---|---|---:|---:|---:|---:|---:|
| #158, fixed Final150 Train1400 six YOLO views | six banks sealed, exit 0 | two archived endpoints; 600 canonical images per bank | 151.05 s | 146.16 core-s | 151.03 s | 0.629 GiB | 8,629,753 bytes |
| #159, six missing original Full-role banks | six banks sealed, exit 0 | existing frozen F3, RTFull, RF-M Full50 and C4 Full120 sources; same 600 per bank | 261.69 s | 260.79 core-s | 261.67 s | 0.760 GiB | 21,595,227 bytes |

Inner receipts SHA-256 `e9477bccd0265b79f556b415a37e9d93f21e96b019109a8eb957bb048edb066a` and `1e010f54639a0ec0e6858cf346a64fa3da27757df170aa4492e53ee865560075`. Source pins `59d8d5cebd454486f457028a685f13fd1aef56ba` and `5a0297558aff1188643f6447c06cfeb653746916`. Existing R1 Full four banks and R34 Full H600 bank are reused, not run again. No production model, Test1000 or package changed.

## Interpretation contract

- **REF26 → Mixed25:** remove R34 X Full at the frozen ×4 slot. Distinct from switching every remaining Full source to Train1400. Keep surviving slot weights; total becomes 42.5 instead of 46.5; the original scale-4 raw credit/bypass feature uses that arm's denominator without retuning.
- **Mixed25 → Clean1400-25:** same physical slots and 42.5 weight; use fixed or lineage-matched Train1400 parents, including the jointly audited non-YOLO choices. The changed training histories vary alongside image-exact exposure. Not a pure causal intervention and not a brand-new transfer set.
- Of H600, 455 images share reviewed scene groups with Train1400 even though no raw stems overlap; 145 fall into 132 held-out scene groups. Clean here describes detector training exposure, not scene independence or untuned historical evaluation. S0 uses the frozen fold-routed H600 credit models, not the full-H600 deployed scorer, and stops before SAM33/Agree20/HS. Nothing about online transfer is identified by three different base AP values alone. Same-operation historical pairs and their incremental comparison to actual online reports are a separate computation.

Base stage is a separate one-time persistent user service. Its signed input gate binds both terminal SHA values, checkpoint identities, canonical image fingerprint and the frozen inventory before opening evaluation labels. Runtime ceiling 14 CPU core-minutes, 20 service minutes, 6 GiB RAM, 0.50 GiB new disk, no swap, one CPU/one numeric thread, CUDA invisible, nice 19 and idle I/O. The first 32 images count toward the only execution. No previously unapproved per-mechanism replay is part of this receipt.

The production replacement completed and released before start (FIFO idle, I/O pressure full avg10 0.15%). The base service launch had 12,590,092 KiB MemAvailable, systemd invocation `b8d5a694de124f9abbe2330c4d34fbac`, reviewed stage SHA `79088b32816ed8a83809bcfc0d1c8fbffa6830f2bd01325e7a10f0ae5ddc6c9a`. The first-32 actual admission passed (21.2239 CPU core-s / 21.4702 wall s, 519.5067 core-s conservative projection vs 840 cap, kept within final stage).

## Base stage official result: `THREE_LOCKED_BASES_SCORED`

| Common H600 S0 arm | mAP50–95 | AP50 | AP75 | AP90 | AP95 | 455 shared-scene images mAP | 145 novel-scene images mAP |
|---|---:|---:|---:|---:|---:|---:|---:|
| REF26 | 69.53766% | 91.72466% | 78.01553% | 35.01980% | 15.47509% | 69.63439% | 66.15215% |
| Mixed25 | 68.05357% | 90.86928% | 76.37569% | 33.68388% | 13.52231% | 68.36372% | 64.54694% |
| Clean1400-25 | 60.48056% | 85.11917% | 65.93145% | 28.26711% | 11.26792% | 62.06373% | 53.48356% |

- `Mixed25−REF26` **−1.48409 pp** overall, −1.27066 shared / −1.60520 novel. This is the loss of R34 with the role's score mass and consequent pool interactions, not its uniquely captured objects, and not an independent estimate of the R34 production contribution.
- `Clean1400-25−Mixed25` **−7.57301 pp** overall, −6.29999 shared / −11.06338 novel. The large advantage of the matched-slot Full group is not confined to Train1400-overlapping scenes. Both Full arms have trained on these evaluation images, including the 145 called “novel” with respect to Train1400. Results quantify a substrate shift; they do not separate exposure, model maturity and training path, nor tell which pool better ranks proposed changes. Only frozen within-pool operation deltas with known matched online outcomes can assess that question.
- Authoritative systemd total: **436.470 core-s**, **437.326 wall s**, **815.5 M** reported cgroup memory peak, no swap enabled. Scorer process receipt: 436.239726 core-s / 436.317430 wall s. Sealed output 8,397,102 bytes. GPU 0 and no detector ran in this scorer. Zero production or variant arms.

Private asset index (SHA-256; raw prediction files stay on TX under `runs/research/clean1400-base-s0-20261218a/output/`):

| Asset | SHA-256 |
|---|---|
| Stage terminal | `35a9ff14a15327e513c35c8b0ab32a7ba48a047f2a5cfccd9068d3ed07fb4b2b` |
| `complete.json` | `941bcae2df11cd7602d6d7bafe8cfe27e044a3f67316e39b9c8f43adba16c2b8` |
| `base-scores.json` (all ten thresholds, 12 classes × three groups) | `bb7456f8bfd32a500710731c81a16036c3386470fe87067523fc77cadf75aa27` |
| `inputs.json` | `9c10e0ea7699f2c5bc76975b482f20ece1e699ed5b787cbce188882e51055ea4` |
| `REF26.json.gz` | `40d8dc6e5d08e1dbc61b930073110b2fac053157eb0472dbd49fc32e3cf33655` |
| `Mixed25.json.gz` | `863ed16d4fa6a3049ac0528e76aefbdb9dc63a2ccb59edd94aa89a07f705fb32` |
| `Clean1400-25.json.gz` | `3bfd21efa61a6d4390dda8ea13728ae3dc9da0aed6a4266fd6398fbba34ba2b4` |
