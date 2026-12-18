# Swin-B Route B: original-resolution two-update GPU admission passed

**ADMITTED_NOT_LONG_TRAIN.** Existing FIFO #143 finished and safely released
the TX GPU after A #142. The CPU prerelease verified the owner-pinned
checkpoint and exact A CUDA parity before enrollment. No new fit beyond the
two authorized engineering updates, no checkpoint saved, no AP, no H600 or
Test1000, no production. The stage-3 alternative was **not** run on GPU.

Two full-size AdamW updates (two native microbatches per update, 768×1365):

| Admission step | Elapsed | Images/s | Peak allocated so far | Peak reserved so far |
|---|---:|---:|---:|---:|
| 1, cold | 3.353 s | 0.597 | 3.144 GiB | 3.652 GiB |
| 2 | 0.904 s | 2.213 | 3.437 GiB | 3.709 GiB |
| Both | 4.256 s | 0.940 | 3.437 GiB | 3.709 GiB |

At their combined pace, 1,400 images project to **1,489.7 s (~24.8 min)**
before export or any full-epoch overhead. The second step alone would yield
~10.5 min/epoch. Neither is a measured steady rate; the wide cold/warm gap is
why this receipt does not establish a training budget by itself. For context,
historical [Co-DINO Swin-L #140](https://github.com/luqie0106/multimodal-object-detection/tree/dbc11a26d1a9d8825e51935881843c94c1870381/research/codino_swinl_tx_20261217/frozen_transfer)
had 44.19 s/update and ~7.26 GiB reserved in its original admission. Differences
include architecture/number of levels, encoder locations, workload, and
MSDA implementation; **not** a same-architecture kernel speedup or an AP result.

The exact A-certified SM120 cubin was loaded once and generated **192 real
driver kernel launches; 96 forward and 96 backward, with zero fallback**.
All 28 Hungarian assignments ran in FP32. Gradients and optimizer effects
reached the neck, encoder, decoder, query category and box heads, RPN, RoI, and
ATSS. Both native positive-coordinate auxiliary query paths ran; the frozen
Swin weights and buffers remained bytewise identical. Staged support files
and the existing training images were not changed.

**Resources:** shared GPU lock 19.752 s, systemd child wall 10.543 s, full
child CPU charged by systemd 10.478 core-s (9.497 through the sealed proof),
TX step-host peak 2.118 GiB, swap 0. CPU prerelease used no GPU, no optimizer
updates, and 6.17 s command wall (6.756 core-s for the full preparation unit
including validation/enrollment). Its initial transport wait used no GPU lock
and was not formal experiment time. New sealed TX assets and scratch stayed
below the 1.2 GiB combined cap. Original receipts, step timings and terminal
JSON remain in the isolated TX result directory; the
[repo receipt](evidence/tx-two-updates.json) preserves their SHA256, operator
counts, per-component checks, resource data and stage-switch readback without
training pixels, labels, image IDs, weights or predictions.

**Recommended next decision:** now worth a separately authorized short
fixed-duration throughput check if a training decision is pending, using the
same lawful input and complete native heads. Its estimate must exclude
warmup and include time for export. This result alone does not authorize
long training, last-stage unfreeze, or a competition submission.
