# Live native FIFO fault-isolation acceptance and 15:00 H2 timer

The exact deployed RTX Linux queue and unchanged resource modules ran all
instructions in a **separate bounded no-GPU scratch root**. These are real
worker, kernel, native systemd and Torch file checkpoints, not a replay
of mocked statuses. All injected failures belong exclusively to the test.

- [Genuine test terminal](lab/proof/COMPLETE.json) and [independent readback](lab/proof/independent-review.json)
  bind the separate exact source hashes and receipts. The main test used
  a 1 GiB / CPU core 7 / zero-swap scope and exited 0 after 33.12788 s of
  measured test work. Its separate, predeclared CPU tail used physical
  core 6, a real original guard reservation, 128 MiB, CPUQuota 25%,
  CUDA visibility disabled and no project GPU lock handle. Its independently
  verified invocation is in the [actual matrix](lab/proof/real-declared-tail-matrix.json).
  In the first main success it is recognized - genuinely new - by the
  unchanged protected CPU-tail matching; then all preexisting active-tail
  cases preserve its same process/cgroup/invocation through true main
  success, nonzero exit, and a real systemd RuntimeMax timeout. The tail
  later exits with real code 23 and independently drops its actual replay
  lock; an independent subsequent job still runs.
- A nonexistent launcher and an actual independent ordinary nonzero fail
  without autoretry, a dependent task with matching-but-ineligible asset
  blocks, an ordering-only successor and an unrelated follow-up run,
  existing manual pause is honored, and an undeclared genuinely populated
  unit causes native system fencing. A retry/resume is refused while it
  lives. Only proof of actual release clears the fence, not manual/system
  pause. The only explicit resume applied in this exercise is on the
  isolated state, after the lab's actual resource release.
- Real CUDA-hidden Torch **synthetic-state** save and independent readback
  exercised the deployed ECDet checkpoint saver. A real Linux SIGXFSZ
  left a 4096 B incomplete candidate without changing the preceding
  checkpoint inode/SHA or E1/700-step identity. This is not a model's
  training curve. Scratch reserve fixtures supplied real-time inputs to
  the unchanged native guard with actual systemd state, documenting an
  expired inactive lease can retire, a fresh pending lease still blocks,
  and a real live older service still blocks. Kernel flock contention
  and return are independently real. The canonical worker state hash was
  identical before/after; no authorized science task was interrupted.
- The original real admission declined once; the earlier observation
  showed CPU PSI some 4.05% against the unchanged strict <4% rule.
  Repeated naturally high periods were captured, not bypassed. An
  authorized retry after three genuinely continuous low samples reused
  the same unchanged original reserve, no overrides and no repeated
  science workload. The actual hardware was never used for inference,
  training, or a new CUDA context in this lab.

## Actual timer state at arming (not a started experiment)

[timer readback](timer/timer-unit-readback.txt) and [service readback](timer/timer-service-readback.txt)
prove the existing TX Linux user manager's one-shot transient timer is
**active/waiting** with OnCalendar 2026-12-19 07:00 UTC, 15:00 Beijing.
At arming the handler was inactive/PID0, with no prior trigger and the
original FIFO still 198 rows. The separately verified training proposal
is H2-X step52→E10, new 80 GPU-minute budget, true previous checkpoint,
strict independent CPU receipt and exact signed source+spec. A real
[read-only priority preview](timer/preview.json) accepted only the planned
new physical #199 followed by hold #200. The actual trigger rechecks
identities, time, physical release, native readiness and signed lab
results; if they fail it does not clear anything or start computation.
The procedure never uses generic resume, and old L/B pending work remains
unstaged within this scope. The Mac can disconnect while TX is on in
Linux; a transient timer is not promised to survive switching operating
systems or rebooting.
