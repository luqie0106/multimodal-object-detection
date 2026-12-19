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

## Native launch closure, r1

Independent inspection found the formal worker's real `/usr/bin/python3`
does not install NumPy. The outer wrapper had imported it transitively to
get standard-library digest/publication helpers. The r1 repair only puts
the import inside the frame functions in the scientific Python environment.
The exact original and r1 frame writers produced byte-identical NPZ and
JSON seals for a Torch frame fixture.

On TX, the actual `/usr/bin/python3 -Bu …/source/runtime.py spec READY`
reproduced the exact intended FIFO spec. The same system interpreter
passed all six clock/lifecycle CPU fixture tests. The separate true cold
execution checked source and historical identities, 600 image names, and
required 0.01273 seconds wall / 0.07692 CPU-seconds. No GPU, native forward,
H600 pixels/labels or FIFO mutation occurred.

- Exact executable source: `a1192afd64d9e45604d5d8ff0f8a73a74e755135`.
- Cold preflight: `0d902deab0cb4457e17e854eae85535fd9de6ac105279b96fa53d01824787398`.
- READY: `bdb9b13432623ee9a08f2263fea98495dd4315ce1077c184397de54e2bc82d76`.
- Exact native spec: `9688ddebd081df6ebdc06463b1e3334cc479f4f386ba16380b07ecc06e0bc854`.
- Earlier staging `caa1cdc…` was not queued and is intentionally retired.
