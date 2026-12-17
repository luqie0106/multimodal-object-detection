## CMGA-R 20261217 • 9423ebc §4–5
Standalone F_A A700 → B700 experiment. No REAL-A, H600, production or detector updates.
Reuses CF paired loader/DN and DC-R 700-step optimizer schedule with seed 20261216,
identical adapter initialization/data order/augmentations/dropout, cgroup accounting,
original FIFO and GPU lock. The service owns CUDA inside the dispatch (not the queue wrapper).
One new zero-init test on I at the actual entry; reuse historical 700/700 prodenv anchor.

* Freeze F_A EMA at 17,500 steps. Only q/k/v/out train. Local RGB to IR (I), local RGB to
  RGB (R), image-mean Q to IR (C). All use the same frozen auxiliary patch embedding;
  Q/K=16, V=64, 12² tokens, zero output projection. No artificial validity mask.
* Evaluate I twice more without updates: horizontal half-cycle of Q alone (shiftQ);
  fixed Q, wrong-scene IR (donor). Deterministic donor with replacement within resolution,
  IR availability (paired loader requires valid files; no authoritative pixel mask), and
  binary IR contrast stratum. Contrast = population std of native PIL L downsized to
  64² via BOX, cut at A700 median. No GT or B result in donor assignment. If a stratum
  cannot supply another scene stop, do not drop requests. No identity-causal claim.
* e05 single and 2:4:4 pool, 2400 paired scene draws. Three simultaneous required
  comparisons: pool I − {F0,R,C} each ≥0.10 pp, 98.333% lower >0 and 4/5 folds positive.
  AP90/95, matching damage, exclusive coverage and two diagnostic comparisons descriptive.
* 42 GPU lock min, 65 CPU core min, 75 service min, 9 GiB RAM, 5.5 GiB reserved, 2 GiB
  disk, no swap. First 20 real updates and first 32 exports included; no proxy reruns.
  On PASS request independent confirmation only. Original score runtime NumPy 1.26.4,
  ensemble-boxes 1.0.11; do not score in training environment.
