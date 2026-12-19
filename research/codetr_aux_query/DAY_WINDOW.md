# Aux: absolute 22:00 GPU boundary, no science changes

This independently staged directory keeps the existing unique **logical** Aux
queue identity: L-R's actual runtime requires its genuine terminal and safe
release. The old deployment and original H2 timer remain untouched. No
queued work is added by this source.

Admission must occur at **actual GPU lease time**, between 15:00 and 22:00
UTC+08:00 on 19 December, with the whole original 480-second GPU allowance
plus 25 seconds for cleanup before 22:00. Host readiness and immediate
dispatch recheck. Parent polls the earlier of its existing monotonic limit,
the signed date cap, and the true lease's wall-clock-relative cap. The
child independently checks the same signed clock before CUDA and per
frame (including following a suspended system). Existing process-group,
driver-release and host limits remain. A late/suspended case stops the
owned child, preserves already sealed partial files, and does not attest
them as a complete or scoreable bank.

One same forward, same native Q32 and both injection families, same
inclusion/ATSS-only rules, pool scoring and approval. GPU 480 s, externally
started CPU score sharing original 1500 CPU-seconds, no swap or new arm.
Actual cold CLI validates closed source and exact historical metadata only.
Tests exercise stale real-runtime dispatch and resume-of-wall-time
decisions using lightweight mock device facts; no CUDA process, H600
pixels or scoring is started.
