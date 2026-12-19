# Native queue / shared CPU sidecar: independently verified Tianxuan exercise

**PASS within the actual test scope.** December 19, 13:57 Beijing time, 33.128 seconds of active exercise, zero GPU computation. An initial real admission attempt was rejected at the original CPU-PSI threshold; the test only started after the original guard passed. Neither the live queue nor the threshold changed.

|Exercise with original native worker and real systemd|Independent result|
|---|---|
|Ordinary dispatcher failure, unit timeout, optional report failure|Missing command 70, child failure 37, real RuntimeMaxSec timeout, report failure 19. Resource proof safe, next independent tasks actually ran; an artifact-dependent task stayed blocked.|
|Registered CPU sidecar added after main-task baseline|Exact same expected source, live cgroup, real PID/invocation, CUDA hidden and actual replay-heavy flock. Original release accepted it by its declared identity.|
|Already-active registered CPU sidecar|Unchanged identity remained alive when separate main tasks succeeded, failed 37, and were genuinely timed out by systemd. All three native releases were safe.|
|CPU sidecar failed before independent successor|systemd showed real exit 23, PID and ControlPID zero, replay flock could be acquired again; independent successor reached a fresh completed receipt.|
|Unregistered newly populated cgroup|Original queue retained its fence and refused resume while the process remained. After actual drain, the automatic release cleared only the fence; manual and system pause persisted. The next scratch task ran only after an explicit operator resume.|
|Shared guard reservations and flock|Real kernel lock contention and release. With the original guard algorithm on a scratch registry, a fresh pending claim and an older but truly active service refused overlapping reservations; expired inactive claim cleared. This used test timestamps and actual systemd visibility, not manipulation of production reservations.|
|Failed checkpoint publication|Real SIGXFSZ left 4,096-byte partial file. Previous valid 450,436-byte file and hard-link inode remained identical; independent CUDA-hidden Torch re-read recovered step 700. Payload is synthetic, filesystem/kernel/Torch and the original publication implementation are real; not proof of a live model's numerical continuation.|

Proof COMPLETE SHA256 **da12a0278d5166e4cd598af040a23940c41e0a109fc328d5331ac1146ee9a131**. Durable independent signature **44cd74fcc8ab3d4ef9a478b813bd411376ccc5151193d5ce67d95d9a452fe4bd**. The canonical queue before, after, and in a separate independent read matched **7d4e52cdd49e56791ace0c0e202757ce7091f8fc0b947a1612648cf9bb121009**. Independently rehashed the persisted four-branch matrix, every emitted terminal receipt, native guard evidence and partial-write receipts. Independent live read found the lab exited 0 and three observed services had no Main or Control PID; no CUDA app remained.

This exercise proves the failed runtime paths above do not force a global stop when release is actually safe. It does not permit bypassing a CPU admission refusal, disregarding an unknown cgroup, dropping an active reservation, or treating future model/resource-specific errors as already passed. No production result, training, or GPU admission is claimed.
