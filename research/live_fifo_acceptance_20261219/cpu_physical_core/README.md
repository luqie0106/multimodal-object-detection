# CPU SMT placement during the protected pre-H2 idle window

The 14:40–14:41 Beijing observations below are a single read-only 3 × 10-second sample. The actual native queue remained at 198 rows, paused manually with no resource fence. No research job was active, no CPU reservation was requested, and neither a trial process nor a GPU job was started. H2's reviewed 15:00 timer and the existing following service were left untouched. The latter's actual main PID affinity was CPU 7, confirmed in /proc/PID/status, with a 5000/100000 microsecond quota. The effective cpuset file/property was not exposed below these user cgroups. Do not substitute the empty cgroup field for this real process affinity.

Local topology is physical cores 0–7, each paired with its sibling +8. The candidate quiet CPU 5 belongs to physical core (5,13), disjoint from the following service's core (7,15) and H2's signed CPU 2/3 with 200% quota (SMT companions 10/11). No H2 was active during this sampling. Other persistent user service process masks were 0–15 and have no claimed exclusive physical core; their observed trial-period CPU work was low. Therefore this is separation from known pinned workloads, not a claim of reserving CPU 5 from the entire system.

| Beijing end | Aggregate CPU busy | CPU 5 / 13 busy | Global CPU PSI some avg10 | Newly accrued global PSI some over actual 10 s |
| --- | ---: | ---: | ---: | ---: |
| 14:40:52.548 | 0.4379% | 0.8024% / 0.1998% | 22.53% | 21.87% |
| 14:41:02.548 | 0.5316% | 0.5015% / 0% | 8.37% | 0.127% |
| 14:41:12.548 | 0.3129% | 1.2048% / 0% | 3.20% | 0.352% |

Memory/IO PSI stayed zero, available memory 12.173–12.546 GiB, zero swap traffic. The observer was essentially idle with zero throttled periods; the native work queue and the measured user parent cgroups showed no CPU limit throttles. The guard itself had one throttled period per interval at its tiny 10% quota and averaged about 0.002 CPU core; that is not evidence it caused the host-wide spike. First interval real contention was present and cannot be called merely average lag. The second elevated reading substantially reflects transient pressure in the prior interval. The root cause was not established, and no active training throughput was measured.

CPU 5 is a candidate for one approved light CPU job when its original reserve checks also succeed, an existing replay lock and unused host commitments permit it, and physical siblings of active, actual workloads are rechecked. If working alongside a GPU stage, require the formally predeclared and validated CPU tail under existing rules before that GPU stage starts; the already signed H2 entry does not have one. The existing selector already accepts CPU 5 but checks approved sidecar logical masks, not by independently mapping arbitrary worker or training masks to physical sibling groups. Placement cannot waive the <4% whole-machine CPU PSI gate; only one of the sampled windows passed. Future actual scope also needs per-process descendant affinity/observed core verification and unchanged memory/swap/I/O conditions. No retry or cold source editing was warranted in this idle window.

`actual.json` SHA256: 9764c1c1cfc6fdc40a1a8d3a38a5255b5c5075c3e3005eb254f6faf841ba1217. Independently reviewed by the other Astra; no duplicate target-machine sampling.
