# R37 scale CPU prototype

Windows only. No dependency installs, checkpoint loads, detector imports or CUDA.
`crop.py` is a data primitive, **not a training-ready C3 launcher**. It keeps
clipped partial boxes, drops only sides <1 native pixel, updates canvas/area and
preserves class order. No training code or shared official source is patched.

The first admission used the same PowerShell child launch inline over SSH,
with separate stdout/stderr, BelowNormal and two threads. Its immutable receipt
is `docs/evidence/r37_scale/summary.json`; `smoke-01` must not be overwritten.
`run_cpu.ps1` packages that launch for a future explicitly needed fresh attempt:

```powershell
pwsh -NoProfile -File research/r37_scale/run_cpu.ps1 -OutputDirectory runs/research/mmd-r37-scale/<new-attempt>
```

No automatic rerun is needed. Data/transform smoke does not admit C3 training,
high-resolution detector shapes, GPU memory, timing or detection benefit.
Before any future C3 training: select reserved 25% image slots, disable spatial
strong augmentation there, ensure collate MixUp/CopyBlend cannot touch those
slots, retain the original augmentation on the other 75%, and test the real
loader/collator and save/restore. These are deliberately not implemented while
the next GPU route remains a decision rather than a launched experiment.
