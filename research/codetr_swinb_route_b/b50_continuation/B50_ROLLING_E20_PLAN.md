# Swin-B: per-epoch durable resume; future E11–E20 plan

**Prepared and CPU-tested only. Do not launch.** No changes to failed #166,
the signed original E10, the prior deployed saver, L, or the FIFO. No new
training or H600 authorization is claimed.

## Training and admission plan

- Resume the real #147 E10/7,000 snapshot, SHA256
  `e9d4e5d0e67c7fa5710a42e438696abe5dbf9229d83270cfc5f4c6ddeafb89d5`.
  Train E11–E20 only: ten Train1400 passes, 14,000 additional microbatches
  and exactly 7,000 effective updates, from 7,000 to 14,000 absolute.
  Same 1024-aspect route, Swin-B last-stage-only trainable backbone,
  original heads/aux, BF16 with the protected FP32 operations, paired seed,
  optimizer groups, sample order and update accumulation.
- Retain the original LR program, not a restarted schedule: base
  multiplier 0.10 to 0.50 over the first 700 extension updates, then the
  original absolute cosine to 0.10 at update index 34,999. That horizon
  does not authorize E21+. Restore saved moments, absolute step and RNG;
  there is no re-warm if resuming a completed intermediate epoch.
- #166 measured 99.59 GPU-lock minutes, about 99.46 native wall minutes and
  0.841 s/update in E20. Estimate roughly **101–108 min GPU hold/active
  training service**, allowing ~1–4 min for ten new saves and variation;
  neither new large-checkpoint latency nor GPU throughput is represented
  by the CPU fixture. If approved from scratch, propose fit ceilings of
  GPU 125 min, CPU 135 core-min, service wall 135 min, RAM 9 GiB,
  CUDA reserved 7.35 GiB, disk 2 GiB and no swap. Run original CPU /
  host / lock admission and substitute real E11 save latency into the
  resource projection before incurring further full-epoch work.
- After a verified E20 release only, a separately authorized frozen H600
  job can use one joint forward for native Top100 and FP32 raw300, then
  CPU official mAP50–95, AP50/75/90/95 and per-class from the same sealed
  candidate set. Proposed inherited final evaluation ceilings are GPU
  12 min, CPU 20 core-min, wall 30 min, RAM 8 GiB, reserved 7.35 GiB and
  disk 0.35 GiB. No additional pool sweep, Test1000, production or E30+.

## Exactly what is saved

1. **E11 through E19:** one `latest.ckpt`, replaced only after the next
   genuine epoch-boundary checkpoint was written to a private file,
   file-fsynced, loaded from that file with weights-only Torch, checked
   for tensor finiteness and the actual model/AdamW shape/state, SHA256
   read back and checked against the absolute clock, RNG, sampler,
   original LR/group identity and the original frozen model fingerprint.
   Each epoch records the new SHA, size and time. It includes trainable
   model state, all buffers, full AdamW moments and options, the
   scheduler/next update, Python/NumPy/Torch-CPU/all original CUDA RNG,
   deterministic next-epoch sampler/hash and the committed accumulation
   state. Frozen parameters reconstruct exactly from the pinned official
   source and fingerprint, as with the already verified E10 compact
   format. B originally has no EMA or BF16 GradScaler; those factually
   disabled states are explicit, not synthetic tensors.
2. **E20:** replace `latest.ckpt` with a full-model resume file. Keep
   immutable `epoch-20/resume-full.ckpt` as a hard link to that validated
   inode and separately save `epoch-20/native.pth` plus verified manifest.
   The parent directory publish is atomic and cannot overwrite an earlier
   endpoint. H600 needs the complete released pair, not a partial file.
3. **Failure:** Linux rename exchange retains the previous inode until
   directory fsync; write/readback errors occur before exchange, and a
   failed commit fsync exchanges back. A retained partial file is evidence,
   not a resume candidate. The first failure falls back to the signed E10;
   thereafter keep the latest verified completed epoch. A new explicit
   permit must pin the prior file SHA and actual stopped systemd/GPU release;
   a new output directory is required, and the original absolute clock
   is preserved. Do not retry automatically or overwrite any earlier
   artifact. A full rolling state retained after an endpoint publication
   failure still needs a separate authenticated evaluation/publication
   action, not another epoch.

The retained space is one compact state during training, not ten files.
From E10's 765.3 MB compact and 504.4 MB native sizes, two simultaneous
compact copies peak near 1.53 GB, and old compact + estimated full
terminal state near 2.04 GB. The terminal hard link avoids keeping two full
copies; with separate native weights expected retained use is ~1.77 GB.
The actual writer enforces the unchanged 2 GiB scope before growing the
files further. Estimated write traffic is ~8.66 GB over ten epochs, not
additional retained disk. A literally self-contained full model at
**every** epoch, rather than one exactly reconstructable from its immutable
frozen parent, would need separately reviewed scratch space; this plan does
not silently increase it.

## Evidence and remaining launch boundary

The exact future runner was exercised on TX's ext4, original
PyTorch 2.7.1+cu128 with CUDA disabled. The real writer and reader used
small Torch tensors in isolation (not model training). 21/21 tests cover
E11→E12 publication/restoration, actual Atomic Linux operations, write and
validation failures, disk limit, fsync rollback, immutable endpoint,
stable companion L behavior and denial without the prior release.
See the fixed CPU receipt. Multiple isolated reruns used very low CPU;
there were no full-weight saves or CUDA admission in this work.
A new manifest/owner permit containing the new code identity and
checkpoint policy must be bound before any real launch; the old #166
permit is intentionally unusable on this future runner. No further
epochs or measurement are started by this document.
