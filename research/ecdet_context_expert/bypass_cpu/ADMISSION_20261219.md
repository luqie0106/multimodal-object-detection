# Authorized ECDet-X bypass: first CPU window deferred before execution

The owner's exact approval `Sentinel_a57dda01f64c819195b2fe94022cc23c` covers
24 CPU core-minutes, 32 active wall minutes, 4 GiB RAM, 128 MiB new storage,
zero swap and GPU. The approved identical all12 ORDINARY/CONTEXT treatment
remains scientific pin `56086481b36dc40a1cbf40710c6b6e81ff396bf4`.
Transport-only pin `0aa6477e7d78e992e0526875615f6ff19acd159e` did not change
either science code file. The owner's 15:00 H2 launch was not changed.

* L FP32 completed at 14:10:32 Beijing, its service was inactive/PID0 and the
  original heavy replay lock was released. The sole operator gave this
  CPU attempt clearance, keeping the one admitted native headroom test.
* At 14:11 Beijing the existing sidecar's native reservation refused at
  `control.py:97` with `Current pressure is already elevated`. The gate
  requires 10-second-average CPU some <4%, memory some <1%, and I/O full
  <1%. The exact guard snapshot was not printed. An independent readback at
  14:11:26 recorded CPU some **7.02%** and memory some / I/O full **0%**;
  those are after-refusal readings, not retroactively the admission sample.
* The independent unit was not created (`not-found/inactive/PID0`), there
  was no reservation, output directory or score process, and the replay
  lock remained free. No H600 labels opened, no progress/result, zero GPU
  and zero scientific CPU execution. This is **GUARD_DEFERRED_NOT_STARTED**,
  not a scientific negative or an executed stop result. There was no second reserve or
  attempt to bypass the gate.

Run directory: `runs/research/ecdet-x-context-wbf-bypass-20261219a` on TX.
Permit SHA256 `e4585d969651b15fc4b920a2de092fe8ba57c35ce7bbcb2c14af234cb7c0a8ef`;
readback `admission-deferred-1411.json` SHA256
`29cf0600328777d0ba6a7bafc3cd03dfb1a3c7eba156d60163ccca9267bf1a77`.

A later safe slot is a coordination matter, not a changed experiment.
The current dispatch wrapper intentionally expires at 14:22:45 Beijing:
do not reuse it by altering the clock, loosening protection, entering an
incompatible active H2 window, or reserving again without the operator's
explicit clearance. A new safe window requires only a re-sealed transport
window, reusing the exact frozen experiment, caches and original cumulative
limits. There is no authorization for GPU, Test1000, production or reruns.
