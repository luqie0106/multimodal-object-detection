# P2 MEDOID: exact resume from #177 with the revised cumulative GPU cap

#177 was an actual SAM resource-admission stop, not a new ranking or fusion failure.
The original 61.8 LB 1,000 final text files and 100,000 S0 rows were reproduced
exactly; the valid intervention bank identifies 3,662 seats in 844 images.
It requires 2,629 distinct pixel prompts on 840 images across 3,611 rows
(the other coordinate updates match existing pixel prompts). The first 32 images
included 17 encodes and 28 distinct prompts / 45 misses. The unchanged projector
estimated 647.484 s remaining against 590.483 s; actual attempted lock use
was 10.586 s. At that boundary 17 atomically committed, SHA-pinned aligned
NumPy evidence files existed, not a complete SAM result. They are validated
with the real SAM CPU environment, every retained official prompt is compared
exactly, rows drawn from old LB evidence agree field-for-field, repeated misses
share one result, and every candidate mask field has original shape and dtype.

The revised owner authorisation is precisely `Sentinel_1af5c82a822c8191b03b4c31d0cabd77`
and increases only the cumulative GPU lock to 900 s. Unchanged CPU: 1,440
core-seconds; unchanged service wall: 1,920 s; RAM 9 GiB; no swap; disk
0.4 GiB; 4.6 GiB CUDA reserved warning/telemetry and original real headroom/PSI
gates. The previous total was already cumulative: 523.824 CPU core-seconds,
545.586 s service wall and 12,853,248 bytes. Booking 526 CPU / 548 wall /
14 MiB / exactly 10.586 GPU seconds includes all attempted runs and this
small preparation. Remaining: 914 CPU core-seconds / 1,372 wall seconds /
889.414 GPU lock seconds, 241.930 s above the original remaining-GPU projection.
The prior identical family LB emitter took 6.875 CPU core-seconds / 6.866 wall
seconds; even reserving tens of seconds for format/assembly the budget is
credible, not guaranteed. The same conservative admission formula is applied
to the next 32 uncached official-prefix positions; any adverse resource gate
stops with a separate receipt, no automatic retry.

Sealed #177 CPU outputs and 17 mask banks are byte-copied and validated in the
new run directory. The 823 unprocessed images / 2,601 exact missing prompts /
3,566 missing rows only are sent to the same SAM model; RGB image, mask settings,
and original SAM33→Agree20→HS→Top100→ZIP are unchanged. No detector, no old WBF,
RC, P2 seat/Fusion replay or parameter change. The working original ZIP and
all old failure receipts remain immutable. Completion requires all expected
unique prompts, exact row identity, safe real terminal and independently
checked 1,000-file CRC and SHA package; no automatic online submission.
Native E7 independent authorization retains the three short lanes plus holds,
protects the unfinished B job and permits only the operator’s exact new rank
and native fence. An extraction-only hold is not a scoring success; actual
sidecar CPU terminal/drain remains the queue operator’s handoff prerequisite.

### Order-only re-seal after EDGE recovery

The independently completed EDGE R1 now occupies native physical #184 / rank
`(168,13)`, followed by actual manual hold #185 / rank `(168,14)`. This new
isolated runtime ID uses only reviewed rank `(168,15)`; it binds both native
release/proof hashes, exact EDGE CPU terminal and sealed score, and requires
original #170 C4 plus the long B job to remain unstarted. The previous cold
rank-13 bundle remains on disk and must not be run. Using a distinct directory
does not change the prior #177 failure, 17 verified NPZ banks, models, math,
resource limits, accounting debits, or stage runner. No detector or old S0
replay is allowed.
