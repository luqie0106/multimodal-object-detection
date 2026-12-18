# Same-position B10 dual-readout revision accepted

Actual FIFO order after the atomic transaction: **#145 L running, #146
original B cancelled/superseded before any execution, #147 revised B queued**.
No pause, preemption, change in execution priority, or scheduler restart.
The transaction used the existing queue's validation, control lock and
atomic state writer. Before committing it required #145 still running,
#146 still last, at stage 0 with no start/PID or execution files/units,
and its original stamped spec SHA exact. The original job release files
and the previous scientific record were not modified.

CPU preflight with the pinned SHA verifier passed against 34 frozen asset
rows and the historical isolated CPU environment matched all six recorded
package versions. Initial CPU registration had a module-variable typo
before taking the queue lock, no queue mutation; the abandoned preflight
and its reason were preserved. The corrected independent source seal was
verified before the single accepted transaction. No experimental GPU
process was run at this report.

## Exact scope

- Fit: same 7,000 updates / 10 epochs, A-original official parent, Train1400,
  final Swin stage + whole detector, same data/order/seed, aspect, precision,
  LR and loss. No restart or new dose. At the just-completed terminal
  optimizer state, save the usual entire inference checkpoint and **one**
  complementary compact atomic resume file: AdamW, scheduler formula and
  absolute counters, sampler identity/position, active weights, buffers,
  original frozen fingerprint, Python/NumPy/Torch CPU and CUDA RNG. The
  existing 2-GiB ceiling is unchanged; if safe final closure cannot provide
  the sidecar, preserve and report the original complete inference model.
- Eval: **one** final-forward sweep on the official image-only H600 manifest.
  Its original native100 decode and score are preserved. The identical
  logits and boxes also produce an independently sealed raw300 FP32 readout
  of query×class pairs. No new image or query forward, no second pass, no
  altered native100 ranking, and at most 40 MB additional raw artifact.
  Original H600 export limit remains 12 GPU minutes.
- Isolated CPU: score native100 first; a separate CUDA-hidden existing lane
  may compute the fixed C3 ×4 substitution in P2E2 and P13E2, preserving the
  ECDet ×2 slot and all other banks/witnesses, weights, NMS and RealCredit.
  Both complete historical REF banks must match the true replay
  point-for-point before comparison. If either fails or resources do not
  suffice, keep native-only and report the blocker. Dual-pool cap
  20 CPU core-min, 25 min wall, 5 GiB, zero swap/zero GPU. No H600 fitting,
  Test1000, production, alternate fusion recipe, or automatic promotion.

[Actual queue read-back](evidence/b10-dual/queue-readback.json) ·
[Original preserved queue record](evidence/b10-dual/supersession-original.json) ·
[Preflight and manifest](evidence/b10-dual/preflight.json) ·
[Fixed comparison](evidence/b10-dual/comparison-lock.json) ·
[Independent CPU equivalence fixture](future_dual_export/CPU_FIXTURE.json)
