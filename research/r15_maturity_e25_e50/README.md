# R15 fixed RF-DETR-L / DEIMv2-L maturity endpoints — engineering preparation

**Not started.** Owner approved four Train1400 endpoint exports on H600 with a
single frozen route per checkpoint. Execute only after the controlling P1/P2
CPU tasks are both verified terminal without reservations, and in front of the
B restore smoke. L formal training is not connected to this task.

- Endpoint identity is the six archived E25/E50/E100 checkpoint hashes and size
  pairs in [plan.json](plan.json), distinguished from package and original E100
  candidate hashes. The 25/50 counters are 2,200/4,400 EMA updates, not
  optimizer-non-skipped counts. E75 remains untouched.
- Keep R15 RGB1024 family semantics separate. RF uses archived R15 model config,
  the verified 1.12.1 native TrainConfig/DataModule, natural-image aspect resize
  and mask, FP16 autocast through the official forward and Top300. DEIM uses
  archived official upstream source and effective config with paths rebased,
  FP32, square 1024/ImageNet, native flattened Top300 and QKV mask validity.
  No new predictions are allowed to pass as mature references. H600 official
  loader may consume file identities and original dimensions from its existing
  annotation file; no target labels are passed to either detector or written.
- E100 eight frozen roster positions are a no-intervention exact RGB witness;
  compare class/coordinate/score/order/count row-by-row, **no tolerance**.
  Only after an exact E100 can that family forward each E25/E50 once on all
  600 images; the first 32 of each count in the same pass. Block that family
  on an unexplained difference. No E100 full export/retry by this package.
- Four output banks preserve each legacy normalized candidate, true
  zero-based pre-drop native rank, stable family record order, image ID and
  dimensions. Seal SHA/dimensions/reserved/CPU. No model fitting, SAM, Test1000,
  or deployment weights. No output modification to mature archives.
- One unmodified FIFO/GPU lease and independent systemd service for inference,
  caps: shared 14 GPU minutes, 20 CPU core-min, 25 wall, 8 GiB physical RAM,
  4.5 GiB CUDA reserved, 0.30 GiB new disk, no swap. Existing host pressure and
  memory reservation controls preserved. Independent CPU evaluator, if
  released after verified export, can safely use those banks; never make B
  wait for an unevaluated scientific conclusion or score two full output
  chains within the GPU lock.

Local validation: stdlib static checks and synthetic native row converters
verified clipped/invalid and discarded class rows preserve original ranks,
strict score mismatch is detected. No Linux/Torch real forward or E100
parity is claimed from static or synthetic checks. The existing TX model
runtime manifests and original source digests were inspected; original
Windows and current Linux dependency builds can be different, which is why
the exact witness is decisive. Thermal/load variability means 9.04 min is
a historical extrapolation before current probes, not guaranteed.
