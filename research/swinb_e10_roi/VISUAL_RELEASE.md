# Frozen E10 RoI: one real attempt with a separate perturbation clock

Authorization: Sentinel_669adfb96b308191b69d1c07732320a8 (20:22:48
Beijing). This is the GPU entry for only frozen visual B/C from
e0c0e82, not B's RoI training, M, E20, H600 training, Test1000 or
production. E7 has priority and need not wait. Both use one exact 600-image
native E10 RGB forward, without labels. Two immutable output seals;
base assets survive any perturbation failure. Never fill a
missing perturbation column; the full CPU scoring adapter
requires real 600/600 perturbation evidence. No new scoring policy.

- 900 seconds base, including FIFO/setup, the first 32 checked frames,
  real E10 load, 600 main feature passes, base RoI, sealing and final
  cleanup charged by the outer actual lock clock minus the C clock.
- 600 seconds extra C, for the four existing ±5% translations evaluated
  on the same packet's feature maps and writing the C rows.
- Combined 1,500 seconds, native systemd, RAM 8 GiB, CUDA reserved
  6.8 GiB, new disk 3 GiB, single physical CPU core, zero swap. First32
  forecast can preserve full base when the C clock alone is unfit; no second
  feature pass or hidden automatic recovery. CUDA faults are fatal.
- Exact historical witnesses come from original E10 same-forward
  raw300 and the 600-image completed multihead archive. Cold release
  reads only first32 original .npz frame hashes; no label/weight load.

Prepare in runs/research/swinb-e10-frozen-visual-20261219a/source.
Copy only visual_release.FILES, no weights/prior output. Use the actual
system Python with CUDA hidden: visual_release.py cold <commit> <source
SHA JSON>. It publishes dormant READY, historical prefix and FIFO spec
without GPU/queue. Independent reviewer binds source, ready_sha256,
fifo_sha256, historical_manifest_sha256 and child source_files into the
review JSON described in bound(). The only original queue operator owns
enrollment and stop. Live binding checks the original native queue
PID/fence/token and inherits its physical lock.

Full gpu/sealed-h600.json can pass existing visual_replay.py/E05 only
after genuine outer release. If only base completes, preserve
gpu/base/base-seal.json; do not send it to full visual C scorer or
rerun backbone. This is not a claim that E10 checks or AP passed.

The original 22:00 Beijing wall stop is bound in READY and the child
release; admission needs the full 25 minutes plus 28 s cleanup before it.
Running work follows the earliest of the signed UTC boundary and the
original cumulative clocks. The native dispatcher waits at most 1.5 s
only for its own already verified claim's initially absent PID/PGID.
