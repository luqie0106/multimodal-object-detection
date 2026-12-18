# V2: same-forward D endpoint recovery

This narrowly amends the [frozen formal scope](https://github.com/luqie0106/multimodal-object-detection/blob/4b9661832a3a7ab127f1ee8f36c18a6ec0616a2d/research/hybrid_qf/der_train1400/FORMAL_BUDGET.md) following explicit owner approval. The original export stops remain intact. These are implementation and dispatch receipts, not AP results.

- **Observed mismatch:** original A/H export both stopped on D of their first authorized image. Their 300-row current exports disagreed exactly with the respective archives (110/45 class-order mismatches; maximum score discrepancies 0.00027856/0.00011266). The sanctioned current D_A extractor also has zero exact six-field matches per image against the historical R20 bank on three archived B images, even when order is ignored. Independent CPU tests reproduced the A/H historical input tensors bit-for-bit. Pinned D checkpoint/hash, underlying source and effective FP32 input do not supply a demonstrated exact historical recovery. No tolerances, rank matches, or feature reattachment have been used.
- **D_A:** restore data access with the same pinned Final100/R20 EMA and the original true inference/source-link checks; emit this forward's exact current FP32 candidates and query identity. Existing B data and its disjoint B243/B457 assets are unchanged. The historical A candidate archive is verified separately and does not supply candidate rows or features.
- **Mature H:** same current FP32 R28 XFinal coordinates and query in slot XFinal ×4; same current FP32 IRX Train1400 Real in ECDet ×2. R remains exact archived RF native Final ×4, including row values and ordering. Exact archived S0 P2E2/P13E2 is independently replayed first (38.5/42.5). REF* replaces D and E in their original slots only and runs the untouched core; original XFinal and ECDet each keep their distinct original NMS70 ingress, all other 23 streams/gates/credit/witnesses remain fixed. V2 is evaluated against that joint D+E reference at S0; the old reference is reported separately. It is not a full RealHS or production result.
- **No fresh B forward:** bind #122's certified D to #124's successful R-only recovery, together with the completed whole B700 admission. Mature H only, no additional A-only evaluation; the two training arms and hyperparameters, all 100 open seats, diagnostics and controls are unchanged.
- **Original immutable stops** charge A 6.560175 GPU s, 39.747047 core-s, 46.080420 wall-s and H 6.954069 GPU s, 56.855755 core-s, 65.164289 wall-s. Recovery subtracts these from the original stage limits, and conservatively debits an additional 15 core-s / 30 wall-s per stage for operational prep and CPU diagnosis. GPU budgets still total at most 63 minutes across A/H/T. No V1 order/gate change, no H fitting, no Test1000, no production and no main mutation.

## Reproducible dispatch

The two export source variants in this directory are each the exact deployed bytes; the same dispatcher is used for both. It consumes only the original prior-stop receipt and charged CPU admission, then seals a finite independent user-systemd task on the existing queue and shared GPU lock.

| stage | Original FIFO slot | recovery | sealed source manifest SHA256 |
|---|---:|---|---|
| A700 | 135 | v2-train1400-a700-dref-20261219a | 81b91239114349a041dc8c8efb9213b990340aea491bdc5c2c09e1022f40907d |
| Mature H600 | 136 | v2-train1400-mature-h600-dref-20261219a | 0e5e8a52ed861f6b72ba5c0927b3df8d8038aa781560064bbc42011ee5466968 |
| Train + locked mature score | only when both real seals validate | v2-train1400-stage-t-dref-20261219a | in its independent run plan/terminal |

The T implementation and original preregistered controls live in this directory's parent; T's start is not inferred from the presence of deployed source. A source can be sealed only after actual forward completion with native row provenance.
