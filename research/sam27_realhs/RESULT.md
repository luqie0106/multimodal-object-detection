# RealHS SAM .27: one verified zero-GPU competition package

The actual original 61.7% production reference was used, not an H600 RGB proxy. Both SAM33 + Agree20 pre-HS and the final SAM33 + Agree20 + HS archives reproduced all 1,000 canonical TXT files **byte for byte**. The incumbent was not modified. Only after these checks passed did the `.27` arm run. This is label-free packing, not a scored evaluation or a submission.

The S0 parent is the same frozen 26-route, 46.5 total-weight WBF/RealCredit/TransferExpanded/NMS90/Top100 output (`b78ef0…`); none of those stages were rerun. All 99,980 original row identities and exact SAM2.1 prompts/masks were reused. The geometry step from original to mask changes from `.165` to `.135` only where the original S2 rule allows it (`.33` → `.27`, same half step and 10% per-edge gate). Agree20 uses the original prompt and mask and remains `.20` with floor `.001`. HG1 HS rechecks `[.50,.995)` against the modified primaries, scores hedges by `.03 ×` primary score, and uses original stable Top100. No model reprocessing, new SAM masks, labels, parameter search or leaderboards were used.

| Quantity | .33 exact anchor | .27 candidate |
|---|---:|---:|
| Primary rows | 99,980 | 99,980 |
| Eligible post-geometry HS hedges | 94,522 | 94,436 |
| Hedges surviving Top100 | 5,426 | 5,415 |
| Original primaries displaced | 5,406 | 5,395 |
| Final TXT / rows | 1,000 / 100,000 | 1,000 / 100,000 |

Changed predictions in all 1,000 images; 7,733 final rows were identical as complete TXT rows. A large affected row count is not a measurement of AP. Final ZIP CRC and official membership/12-class/format/in-image/maximum-100 check passed on the host; the Mac copy independently matched the SHA and passed its own syntax/shape check. The deliverable retained at the operator's local production area is `results.zip`, 2,498,089 bytes, SHA256 `984bf33b8a1973916662a6bb0c2e392e871b7f319b9dc75bf8da332e5cc179f7`.

Systemd `mmd-sam27-realhs-20261218a.service` invocation `357bbb2667c840ae804099344b22b9d3`: successful exit 0, physical core 7, 40% CPU quota, nice 19, idle I/O, no swap; **21.287 CPU-core seconds**, **53.207 wall seconds**, **233.7 MiB peak**, **14,664,318 bytes** guarded working output, **zero GPU**. The shared CPU replay lock was released and the extant Swin-L train service remained active. These are engineering receipts, not GPU throughput claims. Assets/ZIPs are not in Git.

[Machine-readable result](result.json) · [Replayer](replay.py) · [Launcher](run.sh). The earlier [H600 RGB-proxy research result](https://github.com/luqie0106/multimodal-object-detection/blob/026ac66/research/sam_weight/RESULT.md) remains unchanged and is not production evidence. No automatic submission or further variants.
