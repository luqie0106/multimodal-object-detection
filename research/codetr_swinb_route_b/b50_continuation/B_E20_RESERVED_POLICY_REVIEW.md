# Exact B E20 review: reserved memory and phase isolation

## Disposition

No change to live FIFO #175, #172, GPU work, or any task budget. The
current B owner approval explicitly inherits the submitted plan's
other resources. That plan puts 7.35 GiB CUDA reserved under the proposed
fit and H600 ceilings and does not label it telemetry-only. An older
request says to make monitoring thresholds soft before L's smoke,
and a later combined sequence refers to earlier soft alerts/OOM behavior.
That explains the intended separate mode, but does not safely displace
the more recent B-specific signed envelope. Keep current B behavior
unless the owner explicitly resolves this distinction.

The current B fit entry calls the per-process fraction setter and also
stops on peak reserved. H600 does the same fraction guard and rejects
the forward at the end on reserved peak. An otherwise valid forward
could therefore fail an artificial threshold after already producing
candidate output. Neither failure is inferred to have happened.
Historically measured B peaks were well below this threshold.

The review branch implements a dormant two-mode policy. Hard behavior
is unchanged by default; soft requires independent explicit owner
confirmation in the new signed manifest. In that mode the historical
PyTorch reserved number alerts once without an artificial allocator
fraction or a reserved-only exit. It records torch allocated/reserved and
actual device free/total separately. Physical CUDA allocation/fatal
errors propagate, the native/fallback stop is independent, and the
existing driver exclusivity, systemd CPU/memory/swap/PSI/time/disk and
proved release gates are untouched. This is a separate reviewed source,
not a prepared alternate live queue entry. If the owner chooses that
mode, rebuild the fresh permit/manifest with the distinct owner message
and the new source digests; any same-position queue replacement is
owned solely by root, never in-place on #175.

## Verification and failure isolation

- 4/4 focused policy tests passed on TX with no CUDA. Those policy tests
  used mock GPU counters and do not prove on-device behavior.
- The exact revised CPU read route loaded the genuine E10 checkpoint
  and native file on the same TX Torch environment (713 tensors, 386
  AdamW states, 6 groups, step 7,000). Separately the actual historical
  score metrics JSON was passed through the real atomic serializer and
  reread identically. No H600 labels/predictions were opened or rescored.
  In the revised authority, as shipped, absent or the old owner message
  cannot select the optional softer mode. See the fixed CPU transcript.
- The actual #175 workflow keeps era-specific fit release, independently
  read weights, forward candidate seal and score in distinct files.
  Score is a separate CPU-capped process but conservatively still holds
  the FIFO lease through the 12-minute H600 envelope. A scorer failure
  cannot erase the sealed fit/<epoch> files or eval candidate banks.
  It also cannot retry training/inference: none of these stages has an
  automatic retry recipe. A genuinely sealed forward can be reviewed
  and scored independently later without repeating upstream compute.
  A scorer failure must be reported as just that, distinct from a
  completed fit or completed inference. An unsealed/incomplete forward
  does not qualify as a substitute.

## Shared FIFO / L cross-check

The active lease-aware worker stat/digest checks terminal freshness and
fences for process group, services, cgroups and CUDA device release.
Observed Medoid recovery failed, yet the next independent L stage
actually ran, so ordinary isolated failure is not global failure.
The active #172 E10 boundary watcher was armed against the exact original
release and PID; it cannot assert actual E10, nor an independent Torch
reopen, while only in armed state. Its future control waits on the stable
epoch-10 compact, true trainer exit, and driver inactivity. Independent
CPU reopen and native delivery remain separate proof.

One conditional interaction: the active E10 watcher was added after the
task's queue baseline and is not one of the two declared score sidecars.
If the trainer ends before E10, that watcher waits for the running state
to end while the resource probe sees the new service. The probes can
temporarily fail and set a system pause even if CUDA is genuinely clean,
before the watcher notices its task ended and exits. Retain truthful
driver/cgroup observation and do not unpause blindly. No live repair of
this watcher or scheduler was attempted.

The separate forthcoming L decoupled branch puts training and its
milestone validations before H600 and records released evaluation
failures independently. At audit time its readback checked matching
checkpoint/PTH names/shapes/dtypes but not per-tensor equal values
or the compact active weights; an independently validated source
must include that comparison before claiming weight equality. The L
owner was informed. Its future spec must list the newly declared
terminal outcome before treating its wrapper return as a verified result.
