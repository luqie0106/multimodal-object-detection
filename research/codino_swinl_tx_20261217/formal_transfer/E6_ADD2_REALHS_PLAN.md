# Swin-L E6 ×2: single independent RealHS production proposal

**HOLD, preparation only.** No detector/SAM forward, production replay,
Test1000 pixels or candidate contents were opened or generated. Only
official ID/dimensions metadata, source, terminal receipts and file
metadata were inspected. No FIFO change, release ticket or package.
Do not run without separate owner approval or preempt ongoing training.

## Fixed arm and evidence

Six-epoch Swin-L native H600 mAP was 31.6288%. Retaining C3 and adding one
fixed ×2 stream gave mature H600 P2E2 +0.12855 pp (nominal scene-paired 95%
[+0.00328,+0.24541]) and P13E2 +0.04928 pp ([−0.02414,+0.16367]).
See [exact dual-pool recovery](E6_MATURE_RESULT.md). This is small
potential usefulness despite weak native mAP, not confirmation. Both
pools reuse the same H600 and use historical research heads, not the
current deployment head. Production has additional mature/full routes,
different upstream interactions and SAM/Agree20/HS. No online uplift or
benefit from combining L+B is inferred.

Only append, do **not** run the C3 replacement comparison again. The
production predecessor is VP12 V0's already-executed original RealHS
26→27 routing structure. Reuse its exact anchoring/ingress/postprocess
implementation contract, not VP12 candidates, calibration, authorization
or package. E6 only, no E10/B, TTA, thresholds, fitting, ratio,
second variant, or automatic contest submission.

## Exact source pins

The anchor is the **original** 61.7% Train1400 IRX Real + SAM33 +
Agree20 + HS, not a later tie:

- Original ZIP path:
  runs/production/irx-fixed-20261214b/delivery/P13-swap3-IRX-real-SAM33-Agree20-HS/results.zip.
- Existing trusted pinned receipts:
  runs/production/vp12-v0-realhs-20261217a/anchor.json and anchor_fusion.json.
  Previous VP12 execution validated all 1,000 ordered S0 rows and both
  original pre-HS and final TXT archives exactly.
- Installed contract source: runs/production/vp12-v0-realhs-20261217a/source.
  Its package identity is different and is not the baseline. Some inherited
  prose refers to an old IRX same-slot study; only exact baseline fields,
  unchanged operators and proven append topology are reused.

| Item | Expected SHA256 |
|---|---|
| Original 61.7 RealHS ZIP | 4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a |
| Original S0 archive | b78ef0b7314f23e3a7fb27761abab3daec6c8271c558c58212a6002faa308b74 |
| Original SAM33/Agree20 cache aggregate | a82f46e53cfb321fb2b2acbe3e79b8b5f3ea85f2896b9ff4a70a1e57e9bf8413 |
| Original agreement, pre-HS ZIP | 21de318e8110e54bc97b775b12bf2357827a253fd5ca2f43e33496eccbc4fb8b |
| Existing 32-column TransferExpanded/RealCredit deployment head | de8913d3781816ebd0369246bd9c7cbafada08d15304b01ab189a5f2dff4fc78 |
| E6 compact inference endpoint | 6df1872d992d8e647f1d124ba408d2cdd7c09d65110f301afbbc673c39364482 |
| Immutable official Swin-L ancestor | 614254c94b57acbff6a4448f7aa5d6315f8483b115438796e2606ce7a62712fe |
| Existing fused SM120 cubin | ddeacd131db7b57e373e2766c27a033b3a1929ed27c84fae2ddb283e6b4508f7 |
| Official Test1000 identity metadata | 247dc78ba0ae15b9653ab25dec60cef3ef8b2efdd58acbc272852609dd971931 |
| Dimension metadata carrier: original ECDetFull report | 8cee7033f670b7c8ede40c0cafb0fd4b800593f36b6ec0e7caef4817388625b5 |

The compact endpoint still exists at 158,619,319 bytes, observed inode
10498051. It is not the optimizer/resume checkpoint. Reuse the verified
official ancestor, aliases, unchanged model/12-class mapping and cubin
preflight in the #145 environment. No new compile or multi-image GPU
smoke; admission for this workload counts against its hard limits.

## Future execution, only if separately approved

1. **CPU exact anchor before GPU.** Verify the pinned assets with the
   existing canonical replay Python and production source, then fully
   reconstruct the original 26-source S0, all ordered rows across 1,000
   images. Independently replay the original SAM33/Agree20/HS from its
   original cached evidence, and verify every original pre-HS and
   final TXT byte plus original ZIP SHA. Prior successful receipts
   establish available precedent, not a new assessment that ran now.
2. **Single native E6 bank.** One pass on the 1,000 official visible IDs
   in the original order, no labels. One unchanged BF16 Co-DINO 900-query
   RGB-only DETR forward per image, original 1024-area aspect-preserving
   input (both authoritative sizes map to 1365×768), original color and
   preprocessing path, 12-class mapping, native Soft-NMS .80 and max300.
   Reuse the native fused SM120 path. Expect 12 true fused forward calls
   per image as observed at H600, no backward/fallback. Authenticate
   bytes, SHA, official frame/dimensions and orientation, then decode
   the same authenticated buffer using equivalent native OpenCV
   semantics. Especially for the 155 JPEGs, verify EXIF orientation
   cannot alter the official pixel frame; if the existing decoder and
   official frame disagree, stop rather than silently rotating/mapping.
   First 32 images and setup count. Use 1.20 × observed remaining
   single-pass cost plus actual initialization/remaining format checks
   as the admission forecast, with the per-image reserved gate. Convert
   source-pixel XYXY to clipped normalized cxcywh in official dimensions,
   preserve label/score/row identity, and apply the fixed historical
   confidence .001 and NMS70 ingress exactly once after native Soft-NMS.
   No raw pre-Soft-NMS substitution, reconstructed missing rows, or
   extra ingress Top100. Hash/seal the native and accepted banks.
3. **Full CPU merge, exactly once.** Preserve every original route,
   weight, order and role, including C3×4, original IRX Real ×2,
   RFFull, C4Full, Best79, R34 Full, R45 and old R6/R7 witnesses.
   Append one WBF-only E6 stream ×2; not two copies/votes, no new
   witness, no replacement. Reference 26 routes/46.5 becomes 27/48.5.
   Existing WBF .75, pre200, frozen 32-column RealCredit, original
   native C4/Best bypass and stable NMS90/Top100. WBF and the original
   bypass scale use **actual total 48.5** rather than a separately
   frozen denominator or rescaled old weights; alternatives would
   silently change the fixed arm. The add effect is not purely new
   object recall because clustering and score normalization may change.
4. **Unchanged SAM33 + Agree20 + HS.** Reuse only the pinned original
   SAM cache for the same image identity, exact original dimensions,
   model/checkpoint/extraction contract, and byte-equal canonical prompt
   coordinates. No approximate overlap, source-rank or row-ID shortcut.
   An unchanged box can reuse evidence when only its confidence changed;
   changed or missing prompts get fresh deterministic inference,
   deduplicating identical missing prompts within the same image only.
   Continue original Agree20 .20, HS λ=.03, stable final Top100. Do
   not presume new seats/geometry and do not retain old HS choices
   blindly. Report exact hits, new unique prompts, images encoded and
   changed S0/post-SAM/final rows. Unknown cache-hit rate; budget almost
   all prompts fresh. If model/contract/cache validation fails at the
   baseline, stop; individual legitimate misses in the new arm are
   re-inferred normally.
5. **One independent ZIP.** Verify 1,000 distinct official extra-free
   TXT stem entries, valid finite coordinates/scores and class IDs,
   ≤100 rows/image, CRC, provenance, stats and SHA256. Keep original
   archive and all historical directories immutable, no submission or
   strategy revision using Test1000. Use original authorized
   FIFO/systemd and GPU mutex only after approval and safe resources.
   Release GPU between phases while CPU replay/verification is running.
   Any identity/anchor/platform/resource failure is a single
   engineering stop with retained partial receipts, not an invitation
   to re-run or silently change the arm.

## Budget proposed, not consumed

H600 E6 600 true forwards: 255.861s timed loop, 275.656s actual GPU
lock, 260.387 CPU s, 2.600 GiB CUDA reserved and 4.268 GiB cgroup RAM.
Linear 1,000-image forward/boot estimate = 426.4s loop +19.8s setup =
**7.44 min before additional per-file hashing**. Metadata shows 845
1920×1080 and 155 640×360 images, and separately 845 PNG and 155 JPEG;
aggregate official metadata gives
2,887,762,179 visible bytes. Charge I/O/hash, launch and all 32 measured
images; do not assume perfect H600→Test throughput. The current source
filesystem snapshot had 77 GiB free, not an admission guarantee.

Historical near-worst R44 Vote SAM: 99,336 fresh unique prompts, 1,000
images, 413.839s GPU lock and 408.703 CPU s, 595 reused rows. Use this
rather than the much cheaper VP12 cache rate. Historical VP12 full
exact anchor CPU ~277s, treatment ~277s, ZIP ~7s. Combined estimated
CPU ~23.4 core-min plus validation/extra storage, expected service wall
~24–29 min excluding queue waits. Peak historical RAM among these
production references was near 7.00 GiB. Unknown headroom is managed
by ordinary host pressure, dynamic memory/CPU constraints and no swap.

| Hard limit for one future run | Requested |
|---|---:|
| GPU lock export / SAM / cumulative | 11 min / 10 min / **21 min** |
| CPU cumulative | **36 core-min** |
| Service wall | **40 min**, excluding queue |
| Main RAM / swap | **9 GiB / zero** |
| CUDA reserved export / SAM | **3.5 / 4.6 GiB**, sequential |
| New disk | **1.5 GiB** |
| Scheduling | One physical core/one numerical thread for CPU replay; GPU child at most two host threads; low priority, same mutex |

Both GPU and CPU budgets include ≥20% planning margin, all check/setup
work and one attempt. They are not a target or authorization.
No detector/candidate test asset opened and no package generated today.

## Protected, hot, and in place

Owner-only TX hot record:
runs/research/astra-codino-swinl-source-preserved-20261218a/retention-hot.json,
SHA256 8be015ab8b39c5c2669d9d951d7ee76ccab75afc82c6d5e0c6fa3e3d9e6d5329.
It excludes three source/protection/replay directories and seven explicit
assets (protected E5/E6 hardlinks, original E6 source, E6 compact
inference endpoint, H600 export and verification/replay receipts) from
future cold sets. Protected E6 still references original inode 10498050,
nlink 2. No checked cold manifest currently included these protected
assets. No move/delete, source mutation, or global cleanup-policy edit.
E6→E10 and any B combination remain HOLD.
