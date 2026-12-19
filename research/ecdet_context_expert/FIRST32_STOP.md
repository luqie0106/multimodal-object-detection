# Native #193 ECDet-X ordinary arm: budget projection stop

Read-only audit, independent of the GPU/FIFO operator. Original scope
bf44fe02fb1f2dc05cf0354c46fe357ec6764238; unchanged original terminal receipt
SHA256 ac0aab60996d0277606613f8ad2be180dc42d589aa964586d28754eef768670d
at the isolated run's gpu-terminal.json. No checkpoint, no arm completed,
no candidate export and no AP. This is an engineering projection stop, not
an ordinary-vs-CONTEXT result, actual budget exhaustion, OOM, or a numerical
failure. Native receipt exit 1, safe driver/lease release, 29.502617 GPU lease
seconds, 22.716443 CPU core-seconds, 35.114895 active wall seconds including
5.612277 preflight wall seconds. Preflight also consumed 4.610513 core-sec.
Child's true user-service wall time 20.163 seconds, host memory peak 2.7G as
printed by systemd, no swap. First printed batch finite loss 20.0066,
3.7313 s end-to-end, estimated input fetch 0.2291 s, 4,214 MiB allocator
**allocated at the first report** (not a full run's reserved peak).
By installed pre-step hook order, the 32nd step was attempted before an actual
AdamW update; 31 earlier updates ran with explicitly disabled GradScaler.
Only logs support this count, no epoch/optimizer/EMA seal survives.

## What the guard actually projected

At the start of the real epoch loop after weights/model/loader construction,
the next batch initializes the loader workers and runs the first CUDA work;
the frozen guard includes these costs in its first-32 average. There is no
independently recorded graph compile phase or per-step sample after step 1.
It is incorrect to treat 20.163 s service runtime or 3.7313 s first batch
as the steady training rate. The actual check was:

    monotonic_now + 1.15 * (2800 - 32) * first_window_elapsed / 32 + 630
        > lease_start + 2160 - 12

Even using full terminal elapsed as the conservative timestamp bound, the
failed check requires first-window average >0.46761 s/step, or >14.9635 s total.
The fit window is inside the 20.163 s child service. Subtracting the separately
printed first-batch interval and dividing by 31 gives only a wide approximate
0.362–0.530 s range; this is a bound on near-complete intervals, not a measured
median or exact steady-state throughput. First gradients audits (the first
three) are also inside the cold window, not separately timed. Multiplied across
2,768 future steps, this one-off cold overhead becomes a recurring penalty.

The same-machine historical ECDet-X native 1024/b2 end-of-run light-tail
epochs 48–50 measured 271.78–277.20 s of **training only** per 700 updates,
or 0.3883–0.3960 s/step. Historical one complete 600-image native inference
measured 33.6574 s including the forward/postprocessing/native row conversion,
before the separate native scoring/write; the new 30-image chunking has extra
loader, digest and output costs not measured on #193. Old epoch saves cost
2.74–6.49 s without today's independent mmap-and-hash seal. Another comparable
mature S0 double-pool CPU job's measured 663.638 core-s / 666.725 wall-s gives
scoring order of magnitude, not an ECDet-specific benchmark.

## Budget and decision

Remaining from the unchanged scope: GPU 2,130.497 s, cumulative CPU 3,272.673
core-s, active wall 3,564.885 s. No reused trained update; a later authorized
attempt must run both full 1,400-update arms. Approximate design bounds, *not*
committed throughput: 16.8–24.7 minutes net training at the inferred
0.36–0.53 s range, 6–10 minutes conservatively budgeted for both new exports,
and 70–105 s combined for cold setup, four rolling saves with independent
readback, and controlled termination. Including old lease debit this gives
about 24.5–37.0 GPU minutes (tail roughly 18.2 min net fit at old measured
0.39 s/step). CPU scoring is roughly 9–14 minutes on one core; original 55
core-min total is plausible but not demonstrated because the new pair fit and
new exports have no complete CPU cost. No inference here that changing the
old 36-minute envelope is required, or that it necessarily suffices.

1. **Defer** to existing higher-priority work: honest default, protects the
   saved original parent, zero further cost. The intent may be reconsidered.
2. **Original dose only if explicitly reapproved:** charge all old consumption,
   record initial work separately from the later first-window intervals, keep
   first measured steps in the exact formal dose, and cap against measured
   remaining time, separate cold setup and both explicit export estimates.
   Under the original ceilings, still stop if the repaired projection cannot
   clear without pretending cold cost disappears. If the owner instead values
   one full attempt with room for measured uncertainty, a planning envelope of
   42 GPU minutes, 60 CPU core-minutes, 65 active wall minutes with unchanged
   memory/storage/zero swap is a possible separately approved request, not an
   adjustment activated by this audit. Do not disguise fewer updates as the
   approved paired experiment.

No restart, threshold/recipe changes, queue edits, GPU work, scoring, or
publication of raw logs/weights. Exact source traces: on TX the run's
paired_exact_ECDet_fit_and_native_exports.{stdout,stderr}.log and user service
journal, and historical ECDet-X formal Final50 epoch_log.jsonl and
final_export/final_ema_h600_score.json.
