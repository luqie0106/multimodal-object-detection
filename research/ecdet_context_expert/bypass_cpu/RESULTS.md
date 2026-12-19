# ECDet-X specialist: one real H600 WBF-bypass contrast

**Completed; inference-only research, not a production recommendation or
decision.** Original all-category x2 scope, both trained sources and both
mature pools. No detector/SAM run, no fitting or tuning, no Test1000.

## Official local E05 mAP50–95

All numbers are percentages; deltas are percentage points. In all 600
frames per pool, the untouched REF and both augmented WBF controls reproduce
the corresponding old output exactly, including coordinates, score, class
and row order. Both prediction/lineage banks were sealed before evaluator
GT read. The earlier `headline` scoring was itself checked against each E05
class × IoU cell in the trusted scorer.

| Pool | Added slot | REF | Old WBF | Bypass | Bypass − WBF | Bypass − REF |
|---|---|---:|---:|---:|---:|---:|
| P2E2 | ORDINARY | 60.376470 | 60.409792 | 60.470469 | +0.060677 | +0.093999 |
| P2E2 | CONTEXT | 60.376470 | 60.395072 | 60.467035 | +0.071963 | +0.090566 |
| P13E2 | ORDINARY | 60.464079 | 60.545431 | 60.539494 | −0.005936 | +0.075415 |
| P13E2 | CONTEXT | 60.464079 | 60.517099 | 60.534274 | +0.017175 | +0.070194 |

The specialist benefits a little more from this bypass: interaction
(CONTEXT–ORDINARY effects) **+0.011287 / +0.023111 pp**. Its deficit against
ordinary shrinks from 0.014720/0.028332 pp to **0.003434 / 0.005221 pp**,
not to a lead. The best tested combination is ordinary BYPASS for P2,
ordinary WBF for P13. Do not extrapolate a cross-pool production variant
or significance from these small point estimates.

## What the pipeline spent

Each slash pair in this section is **IoU .90 / .95**. All values count GT
coverage/opportunities with at least one qualifying row, not one-to-one
TPs, additions to final AP, or independent stages that must sum. Each
frame shares the same fixed replay, with no GT input until after sealing.

- **Existing detector evidence:** CONTEXT covers 1,279/495 GT before
  source NMS70; 126/56 are lost there, leaving 1,153/439. Of those,
  1,140/425 are already covered by the inputs to the mature WBF, so only
  **13/14** are genuinely new to that input set (ordinary **16/14**).
  Against the actual old *final* detector seats, potential is larger:
  CONTEXT **152/119** (P2) and **157/121** (P13), not raw-pool exclusives.
- **Averaging versus association:** restricted to the observed augmented
  clusters whose projected mature member set was unchanged, CONTEXT
  native-to-fused loses **138/106** and rescues **214/125** (P2), or loses
  **150/108** and rescues **228/123** (P13), compared with the new slot's
  own geometry in those groups. Groups with changed mature membership
  are tracked separately (17,048/15,883 groups across the 600 frames;
  CONTEXT .90/.95 loss **10/2**, **11/6**, and rescue **17/5**, **15/6**).
  These are not counterfactual AP of fixed-cluster re-averaging and do
  not say the mature member geometry was always worse.
- **Consensus and later competition:** source-associated CONTEXT WBF
  clusters that cover **1236/461** (P2) or **1235/454** (P13) exceed the
  honest standalone normalized singleton score on those covered GT.
  Bypass keeps that singleton score, does not invent RealCredit input,
  and lets real credit and NMS operate as usual. Its novel-to-old-final
  losses before pre200/de-dup are **22/7**, **23/7**; between that seat
  and post-credit validity/NMS90 are **100/104**, **107/106**; additional
  final Top100 losses are only **3/1** in each pool. Corresponding
  augmented WBF losses at the last stage are **4/1**, **4/2**.
  Most bypass-stage scarcity is therefore already visible by
  post-credit NMS, rather than being created solely at final Top100.
  The stage report separates suppression and the strict cutoff, but it
  does not estimate a score-only/NMS-only causal AP effect.

This control shows that the added detector's WBF role matters, **not**
that averaging alone caused the entire transfer loss. Coverage overlaps in
the mature input and competition after credit constrain what a raw-box
bypass can transmit. Keep both trained banks; this result does not prove
the specialist lacks competition value or automatically authorize a
package. No follow-on experiment, SAM/Agree20/HS production, or new weighting
was performed. Both fallback endpoints remain preserved.

## Receipts and resource compliance

The first native PSI rejection was **not started**, archived independently.
With one explicitly authorized recheck after three healthy readings,
systemd native `mmd-ecdet-context-wbf-bypass-20261219a.service` started
14:12:34 Beijing, invocation `0ece9089c0884891a595e387351f33a1`; final unit
was inactive, PID0, Result=success, exit=0 by 14:27:08, with replay lock
verified released. Independent CPU6/one numerical thread; CUDA hidden;
**861.051477 CPU seconds**, **861.859664 wall seconds**, **2.532 GiB peak**,
**78.567 MiB** new scored outputs, no swap, **0 GPU**. The 15:00 H2
admission and native FIFO were not changed.

TX: `runs/research/ecdet-x-context-wbf-bypass-20261219a/result/`. See the
aggregate [report](evidence/report.json), [terminal](evidence/terminal.json),
[pre-GT seam proof](evidence/label-free-prefix30.json) and
[sealed-bank manifest](evidence/label-free-seal.json). The exact two
compressed output/lineage banks remain on TX, not uploaded. Report SHA256
`28eda488f36a669f7ae3c92096bae9190c9cff534bc2796efbb81c9c15227e7a`.
