# Verified append-only recovery after sidecar

Exact owner retry approval Sentinel_72c8357d01c4819191b78d37b3057da4. The independent scientific CPU service was really inactive/zero main PID and had completed before admission. Its stale reservation metadata was not deleted; the original resource guard itself reported zero promised memory tail. Host PSI remained zero, no CUDA computation was active, and the existing shared mutex was free. Four consecutive safe projected allocatable-memory samples **9.086, 9.063, 9.062, 9.079 GiB** left the original 3 GiB host floor untouched.

| FIFO index | Independent task | Verified spec SHA256 |
|---|---|---|
| #155 | swin-l-e6-add2-realhs-20261218a-after-sidecar | ea6c3942b03db3b0f178c9e427610bc143201fbfdf217c8809349d211b53e298 |
| #156 | swin-b-e10-add2-realhs-20261218a-after-sidecar | bdd80002c8620387142c8406765d5ca41bc14917107aa20c2d5d8893830364b9 |
| #157 | swin-lb-add2-realhs-20261218a-after-sidecar | 77502c632c347d768843b1acf3279aea757cad8346b54db4c3be1bb8292fdb2b |

All three were actually appended atomically after existing immutable entries, under frozen implementation ab382e93653e5f4deade863be69feeb88cd1422b with the [first attempt debits](FIRST_STOP.md). The FIFO was unpaused. #155 reached active persistent systemd, passed its own host admission, and began CPU anchor replay at the first live check. These are execution facts, not predictions, not a produced ZIP or successful detector admission. No package is promoted before true exit-0 terminal receipt.
