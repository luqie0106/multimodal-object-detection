# CPU sidecar admission: independent reading of the actual ECDet #197 window

**Engineering recommendation:** retain the present shared admission threshold (CPU PSI some avg10 <4). Do not grant a sustained-high-PSI exception. A transient denial can be followed by a short, bounded recheck of all original conditions. None of this changes a live guard, FIFO, process quota, deadline or memory reservation.

Seven real samples and six 10-second intervals, Beijing 13:27–13:28, same ECDet-X worker invocation. Independent reduction of the original sample with SHA256 8ba87a482862ab430898f7b4fdec828d20201a3a690f6d914a249d4bc083d05e. Exact deployed sidecar control SHA256 c95954c3611b23fb9f26b8d647768995d4439d166f13e00a2e12af9470adaf23. No second collector or load test was started.

|Measurement|Observed|
|---|---|
|Whole host actual CPU busy (iowait separate)|8.35–8.63%|
|System CPU PSI some/full (avg10)|.01–.32% / 0.00%|
|Real training process affinity and CPU use|logical 2–3, 1.285–1.316 CPU-core equivalents|
|Training leaf vs parent quota|200000/100000; four inspected parents unlimited|
|Training leaf CPU PSI some/full|0.00–.20% / 0.00%; two of 600 periods throttled, 1.982 milliseconds total|
|Distinct idle physical sibling pairs|CPU 6/14 .20–1.20%/.10–.20%; CPU 7/15 0–.50%/0–.20%|
|Memory/I/O/paging|MemAvailable at least 10.05 GiB; memory and I/O PSI and changes in both swap counters zero; configured 15.20 GiB swap essentially unused|
|GPU and current stage|sampling points 72–100% GPU, 5,060 MiB; same E1 sampled step log .3898–.3952 s, not a with-sidecar slowdown test|

Accounting example: minimum of contemporaneous MemAvailable minus unused active trainer MemoryMax tail minus 3 GiB is **6.53 GiB before any other valid reservations**. This is not a permission to use 6.53 GiB. Actual active jobs and fresh reservations still count under original tail rules. One historical 4 GiB CPU check reservation was ~1,259 seconds old; age alone is no permission to kill/remove a live service. Verify it is not active; an old inactive entry then naturally clears under the original 120 s condition on the appropriate native admission. No reservation was written or cleaned here.

Original code confirms admission tests memory PSI, I/O PSI and CPU PSI before later RAM, swap and affinity assertions. Its runtime watchdog's training-slowdown adapter is hard-coded to the old Dense task, not ECDet-X #197. So neither an idle host nor the legacy watchdog alone is evidence that adding work cannot slow this trainer. For an authorized smallest first pilot use only the existing guard and an idle isolated physical core plus sibling, retain host RAM and no-swap rules, keep stage/epoch comparable, directly measure current-task cadence before/during, stop only the sidecar if contention appears. No historical PBJ state was re-measured: this healthy minute neither explains its earlier CPU PSI 23.67% rejection nor validates a high-PSI policy change. The true native zero-GPU queue/lock/receipt exercise remains separate and not certified by this sample.
