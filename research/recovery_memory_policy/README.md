# Opt-in memory admission for new recovery units

This is a minimal helper for existing persistent user systemd launchers. It is
not a new daemon, dispatcher, queue policy, retry engine or hot override. No
live or existing sealed job, worker, priority, CUDA cap, GPU lock or original
experiment/smoke contract was changed. An eligible recovery can explicitly
adopt this helper when sealed; otherwise it has no effects. Rollback for
unstarted jobs is to use the original sealed launcher without the opt-in.

On the observed host the physical RAM is 14.40 GiB, available was 10.48 GiB and
OS swap was 11.20 GiB (4 GiB swapfile plus 7.20 GiB compressed zram). Available
swap was 10.16 GiB. Compressed swap is not credited as extra physical RAM.
The existing CPU-sidecar controller already observes a 3 GiB operational
reserve, 2 GiB emergency floor, pressure samples and physical paging rates;
the helper reads its existing outstanding reservation tails and never changes
its controller or reserved jobs.

Call from a newly approved dispatcher, holding `one_recovery_lease()` over
preflight and the systemd wait. `await_low_pressure` runs before CUDA/GPU lock,
counts against the caller's wall budget, and requires three consecutive low
pressure/rate observations (first sample establishes rate baseline). It cannot
weaken an experiment's existing threshold. Pass both the original approved
limit and its minimum viable model host memory. The helper selects a cgroup
cap no higher than 10 GiB and only with 3 GiB host reserve after current
outstanding sidecar memory promises; no hard cap is increased by default.
Explicit swap allowance is still required. Typical request is at most 1 GiB;
an explicitly authorized larger request is subject to total/free host swap,
existing reservation tails, 2 GiB swap headroom, and maximum 4 GiB. It does
not enable swap devices or allocate swap eagerly. Use `property_args` for
native cgroup MemoryHigh, MemoryMax and MemorySwapMax. Adjustment is per future
launch, not mutation of any live service.

`RuntimeGuard.check()` can join the existing safe checkpoint/supervisor
polling (it does not itself abort a training child or retry). It records and
raises a typed host stop after four consecutive ~5-second bad reads, with a
separate immediate 2 GiB floor. Host stalls and rates are distinct from CUDA
OOM and the original CUDA limit. Preserve old task-specific protections,
budget accounting, cgroup checks and verified recovery manifests. Exception
handling and completed checkpoints remain the caller's responsibility. The
lease prevents concurrent *conforming* adaptive launches; it is not a global
machine scheduler or protection against independently started units, and
must be used within the existing FIFO and service-liveness relationship.

Six CPU unit tests passed including bounds, pressure, reservation tails,
zero-swap contract, physical swap and exclusivity. A separate CUDA-hidden
64 MiB systemd probe wrote and read the exact MemoryHigh48/Max64/SwapMax16
MiB values on the real TX cgroup. No GPU work or training was started. This is
not proof that a particular task fits; first real application needs its own
existing resource and resume tracking.
