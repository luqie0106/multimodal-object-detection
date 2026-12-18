# STOP/HOLD follow-up: one cached candidate merits retention, not a submission now

Read-only audit of existing final and deployed-result receipts beyond
[`c0dc4ce`](../production_opportunity_pinned/README.md). No scoring, model forward,
prediction-row access on Test1000, package generation, job/queue changes or new
experiments. Candidate existence and identity on TX are from the prior
production exporter/verification receipts and file metadata, not fresh reading
of the pixels or prediction bank.

## P2 reserve: Dense1400 **native +2 while retaining IRX Real**

**This is new in the checked submissions, but low confidence.** The historical
D froze **replacement** of IRX Real in slot 25, still 26 direct streams and
46.5 total weight. DR also used the alternative RF composition; DRK added
same-parent K. Their owner-reported score was 61.6 display, below the unchanged
61.7. Neither that result, nor the original [Dense fixed-pool handoff](https://github.com/luqie0106/multimodal-object-detection/commit/d822432), measured
retaining the parent and appending this additional native bank. The latter
handoff compared another slot replacement, not addition.

The supplementary [B2 mature H600 output](https://github.com/luqie0106/multimodal-object-detection/blob/6562a8b7ac06c9c6ee5d03e3ce42145a51b4cc8b/research/hybrid_qf/guidance_h600/deployed/RESULT.md)
contains a fixed **Dense-native+2** control. It does not transfer the query
guidance mechanism; its only material change is adding the fully trained
Dense1400 whole-image RGB detector as a source while keeping IRX and the
entire old pool. The exact two S0 baselines reproduced all 600 images,
keeping fold-specific R6/R7 RealCredit. On the one shared H600 (not two
independent validation sets):

| Exact inherited mature S0 | Native Dense +2 ΔmAP50–95 (pp) | Scene-paired 95% interval (pp) | AP90/AP95 Δ (pp) | ΔmAP on 145 Dense scene-novel images (pp) |
|---|---:|---:|---:|---:|
| P2E2 | +0.04735 | [−0.12836,+0.25496] | +0.09214 / −0.18075 | −0.12509 |
| P13E2 | +0.06112 | [−0.06510,+0.24049] | +0.02840 / −0.03125 | −0.24154 |

P2/P13 folds were 2/5 and 4/5 positive. Guidance − native is only
−0.000449/+0.004280 pp. No basis to reproduce guidance. Scene-novel
readouts are descriptive risk, not a rule to select scenes or thresholds.
Neither intervals, old STOP nor strict-threshold risk alone decides
competition investment; here they limit the upside evidence together.
There is no legitimate pre-test estimate of online gain. This is a
cache-backed optional exception only if a meaningful training job will not be
delayed and there is a genuinely spare submission; I would *not* slot it
ahead of clearly stronger work.

**Precise one-arm proposal, not authorized by the audit.** Reproduce the
original 61.7 RealHS anchor byte-for-byte, append exactly one Dense-native
weight-2 whole-image bank after the old 26 streams (27 / 48.5), do not
replace or downweight the existing IRX Real slot, change a witness or add
native/HS sources. No K, RF2, B2, gating or H600-derived selection. Keep the
bank's original row order, raw 300-cap, original 12 classes and
class-NMS70/.001 entry. Run the original WBF75, native C4/Best credit share
using true source-weight denominator, frozen RealCredit and TransferExpanded,
NMS90/Top100, SAM33, Agree20, HS. Never rewrite the original anchor. Reuse
only SAM prompts whose candidate identity **and** prompt are exact and
recompute the rest; no promise of zero GPU for SAM. If compatible, deliver
one separate single ZIP for owner review, no automatic submission.

**Ready provenance, not a new Test1000 read.** Mature endpoint is Train1400 RGB
Final50 EMA, 35,000 updates, checkpoint SHA256
`3bf95f4ecb9bbb246d15d86327c722045d16b6c7e49a269c677162f46303669c`.
Previous native bank `cd1ac78325ac1179583565c111bae5a23468daef5369c4aa0835ab30b5a95d1a`,
1,000 images / 299,964 raw rows, original 1024 BF16 forward/FP32 decode,
no NMS and no labels. Producer report SHA
`79bb331cf572110c79c78c4e93a1b6c52be2d4bc793129ac879e4a2aba933047`;
mature B2 metrics SHA
`e0037a2ec6688c554ac1b2eca6ac6caf6399ffe3a268fb2254d06a3d9c61909b`.
The old D same-checkpoint replay had 50,619 new prompt rows; the three-arm
batch measured 99,229 distinct new prompts and 403.30 s SAM wall / 3.65 GiB
CUDA reserved, not a forecast of this proposal's exact cache rate. Stated
possible production cap (subject to a new approval): **GPU 10 min SAM only,
CPU 24 core-min, service wall 32 min, host RAM 8 GiB, CUDA reserved 4.6 GiB,
+1.5 GiB disk**, low priority, no swap; no new detector export. Halt if
original anchor, full release/source hashes, the added-channel contract,
32-image capacity or aggregate resources cannot be proved. Do not repair
the evidence by changing weights or outputs.

## Other screened items that are not recommendations

- **H2-DETR:** existing H600 exact same-role C3 ×4 replacement **−0.37978 /
  −0.29123 pp**; fixed +2 while retaining C3 **−0.16562 / −0.08316 pp**.
  TX final +2 metrics SHA
  `b98d04192947c0b62e28dee344f175faed79e11fb7809507886cc8297bb7ce9a`.
  No verified matching production receipt or pre-existing production bank
  in the checked inventory; an additional new forward/chain is not
  competitive with already cached assets given both actual comparisons.
- **Native-detail distill H:** positive relative to its own F0/control
  does not transfer to the intended mature operational anchor.
  At mature H600 in the two pools, final H vs held REF is
  **−0.08092 / −0.13368 pp**. Keep as mechanism evidence, not a late
  package or add-on from an unrelated training lineage.
- **HPR-DC and Reg-IR8:** real recorded H600 S0 signed increments are tiny
  and edge effects unstable. HPR T vs REF +0.01404/+0.01973 pp, but vs
  its matched V −0.01311/+0.01548. Reg I vs REF −0.01972/+0.01572,
  vs patch-query control −0.03774/−0.00044. Neither supplies a bank
  with meaningful evidence of independently realized advantage over its
  intended comparator. Do not launch new production to take these points.
- **RepPoints RP9:** **B700 only**, fixed W0 joint +0.02754 pp and a genuine
  native localization asset, but .90/.95 final exclusive realization 11/3
  from 70/20 raw, with 51/56 and 36/36 gain/damage. All 11/3 realized strict
  events also had OWL support in that archived comparison. This is not
  independent justification for stacking new open sources or a reason to
  re-run B700. C-Near is likewise only observed on developer data, and its
  several thousandths-to-hundredths of a pp original pooled evidence was
  not stable; neither has a mature legal cache for immediate production.

Do not add Dense-native's increments to the 1280×B2 joint result. The 1280
endpoint literally inherited this Dense native checkpoint, and B2 draws on
its frozen Dense representation and geometry. The same-image error overlap,
ratio-denominator and ranking interaction are unmeasured in that stack.
**No second untried low-cost candidate clears the decision bar on this pass**;
the existing record already covers HSE/E-SIDE/C22, W-only/Hybrid/H4-X,
A-raw, FamilyCap and other closed trials.
