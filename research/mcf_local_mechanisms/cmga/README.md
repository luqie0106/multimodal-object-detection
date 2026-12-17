## CMGA-R §4/5 integration handoff (preparation only)

Not deployed or queued. Parent proposal 9423ebc; DC-R score recovery 0b91e9c.

* Replace the REAL-A-only adapter block in ../execute/train.py, not its old weight hook.
  Use the existing BASE/fa/final.pth F_A EMA (4d6a2478…, 17,500), config, paired
  six-channel cf.cfg, E05 F0/RF/DEIM, and 原 prodenv anchor receipt. Never load REAL-A.
  Construct FrozenECDet(p, arm, -torch.tensor(cf.IMAGENET_MEAN)/torch.tensor(cf.IMAGENET_STD)).to(dev).
  Train only net.adapter, pair seed/loader order and .25 auxiliary black replacement.
  The frozen detector retains native DN; compare zero-init with p(rgb) on the same inputs.
  Check for no gradients in net.base and net.stem (not in net.adapter). Retain DC-R's
  700-step clock, 100 warmup, clipping, optimizer and adapter EMA. First 20 updates count.
* Export I/R/C once and read I with shift_query=True and donor_ir=preprocessed_IR
  separately, never shift K/V. Donors use other scenes, original resolution, validity
  and coarse A-derived contrast bins; use the same diagnostic transform and donor
  validity for each paired read. Freeze bin definition and donor manifest before use.
  Use only available authoritative masks; do not derive invalid pixels from black.
* Use ../execute/score.py series()[0] in the original prodenv for F0/I/R/C/shiftQ/donor.
  Supply those matrices to contract.contrasts, not DC-R's D/V decision. Diagnostic
  differences are descriptive only. Retain AP arrays, single/pool and damage ledgers.
* Budgets: 2,100 steps, 3,500 image exports, 42 GPU-min, 65 CPU-min, 75 wall-min,
  9 GiB RAM / 5.5 GiB reserved / 2 GiB disk, zero swap. Reuse FIFO and unit infrastructure
  after authorization; never launch unmodified DC-R scripts with their hardcoded caps.
* Remaining: integrate actual serial runner, define donor bins and run the first
  genuine preflight steps as part of training if authorized. No torch runtime verified here.
