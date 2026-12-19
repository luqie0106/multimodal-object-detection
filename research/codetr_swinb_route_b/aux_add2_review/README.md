# Swin-B E10: preserve the FP32 query slot, add auxiliary heads independently

**Result: no worthwhile standalone production candidate from these three
fixed additions.** Retaining the whole Q32 slot does not reveal a lost
joint gain. Five of six pool deltas are negative. The only positive point
is P13E2 +ATSS (+0.02293 pp), opposite the P2E2 direction (−0.06469 pp);
all six nominal scene-paired intervals cross zero. This is not a claim that
the auxiliary heads lack candidates or have no future potential.

| Fixed addition | P2E2 mAP (delta pp) | P13E2 mAP (delta pp) |
|---|---:|---:|
| No addition: original L ×2, Q32 ×2 | 60.53186 | 60.54835 |
| ATSS ×2 | 60.46717 (−0.06469) | 60.57127 (+0.02293) |
| RoI ×2 | 60.33898 (−0.19288) | 60.42968 (−0.11867) |
| Both: ATSS ×2, RoI ×2 | 60.38883 (−0.14303) | 60.41968 (−0.12867) |

[Complete AP, paired intervals, fold counts and matching changes](evidence/table.md)
· [All underlying numerical summaries](evidence/complete.json)
· [Sealed ingress and exact pool anchors](evidence/verified-inputs.json)
· [Fixed method](METHOD.md).

No previous arm was fully recomputed. Six new candidate-only H600 S0 replays
used the as-sealed 600-image B prediction banks. The two Q32 baseline arrays
were used directly after exact serialized scores and a further 16 predictions
per pool matched the original rows; 27 baseline inputs plus 1/2 heads, original
B and L weight, all original mature slots, original Top100 rule. This is not
the older three-way split of the B vote. The new practical treatment changes
total WBF votes and includes selection effects: ATSS/RoI use different heads
but share the encoder, and this study does not identify their independent
information or a pure geometrical effect.

Keep the proven B query coordinate fix and the original published conclusions
separate: the previous genuine H600 single-head Q→Q32 gain was +0.87721 pp;
these new arms add ATSS/RoI on top of Q32 and neither refute that single-head
gain nor qualify a production transfer. Continue only already-authorized
independent L validation and model-training decisions; no Test1000 data,
packages, GPU or new weight/candidate tuning.

TX independent CPU unit `mmd-b-heads-add2-fixed-20261219a.service` ended
with real systemd exit 0, PID 0/inactive. 515.424845 CPU core-seconds
(8.59 core-min), 517.746989 wall seconds, 2,386,374,656 B peak memory
(2.22 GiB), zero swap, zero GPU computation or queue mutations.
The separate output directory is
`runs/research/astra-b10-independent-aux-add2-20261219a`: 120 completed
30-image compressed prediction blocks, six scored ledgers, plus receipts;
21 MiB total. Weight/candidate files remain on TX, not in Git.

- Exact executed entry SHA256:
  `8f630bbbe519dbc89dd99e5a54fb7790f1e210006ca5e21dd4de212ca4222bb2`.
- Complete numerical receipt SHA256:
  `152f80d22aae24837cf92976a174b7c63f0bc15495056449b3dcdb21b2e7a53d`.
- Ingress receipt SHA256:
  `8c65f4fb5ff717f3fbbb1f68aa2a7abe0d749f3ff497de08f7c8bb0a43b93576`.
