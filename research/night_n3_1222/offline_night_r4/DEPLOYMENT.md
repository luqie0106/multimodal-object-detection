# TX night continuation, revised R4

At 23:14:34 Beijing on 2026-12-22 the N3 local listener alone updated to
the read-only N2 two-dependency policy. At 23:14:42 the existing night relay
unit alone updated to the durable H/S/N2 player. Both were enabled and active
at the actual 23:15:04 post-install readback with Linger=yes. Native R5 stayed
PID 368962, H #358 stayed PID 598906 running, and the native state had the
same 358 rows. No S, N2-density, N2-formal, or N3 row was pre-enqueued.
No new timer, GPU scheduler, GPU wall cutoff, or production work appeared.

| Service | Live PID | Exact installed unit SHA256 | Exact plan/config SHA256 |
|---|---:|---|---|
| mmd-night-n1-n2-local-relay.service | 603860 | 00edac4f6fef30fd7d9ad80307245dcfd328e73797ca3fbf78e3b51d81cd2175 | 049d18c73849f58457924a86d277c6283c8b4055c68b05d2764df6a11a35bc5a |
| mmd-n3-local-continuation.service | 603741 | 277f5ae22b3d0efd9d6e21e9579f04a3c4e45dd2df8f8026838342092ae5ce55 | cc774063f4d1448a6022a4939359546a0f9a6c05761ba2cf2677cc2414aed4cc |

Actual night status WAIT_H_NATIVE_TERMINAL, SHA
c05026a34653fd5bed364ba347cdda56c58f6ee3a5b198fc7472660a00fada15.
Actual N3 status WAIT_PRIORITY_PLAN, SHA
ded9b4f0ab248729c1c31a66da17d7eed8b13ed8b668b15a31b2930426556f7d.

H and S require a fresh, exact, physically released native GPU terminal before
independent CPU6 scoring. The score child must really execute and exit zero;
the wrapper verifies native lineage, both official arrays and blind seal
before atomically committing exit evidence. A missing systemd unit never
counts as a clean exit from systemctl defaults. Only sealed H scoring can
nominate the original exact S spec. A density profile can use the early H
scoring gap when its real child is live and resources/priority permit;
if not nominated there, an identical durable intent can be used after N1b.
No profiling timer causes a run to stop.

N2's R4 builder (SHA 19410af884a8d9b5b95cad92281e24facf369c8673e9fb11bd8cf8ea03648032)
requires real corrected smoke and measured density terminals, exact physical
release, the complete soft window and disk budget, and books only a full
comparison pair. O/C and T/S use exactly the authorized dose and score each
arm before later registration. N3's compatibility reader reconstructs both
native dependencies, the already booked group budget, formal permit and spec,
and requires actual durable scorer exit for closure. Unknown, corrupt or
insufficient proof is WAIT/HOLD, not authorization.

Real systemd CPU-only success/failure/missing fixtures and isolated original
R5 early/late/dedupe fixtures passed; these were not CUDA runs. The live
source and authoritative state were read after the listener-only replacement.
