# Actual L E6 scoring pool audit (read-only, Dec 19)

**No independent Clean1400‑25 arm is run. Neither P2E2 nor P13E2 has a
Train2000 Full training member.** The actual running scorer emitted the
following 25 base slots. V38/TransferExpanded, RealCredit and the fixed
S0 scoring chain are unchanged; both comparisons use the same 600 H600
images. Add native or one alternative L at the same weight, with native
B E10 fixed, and never make a Full-production or independent-domain
claim from these two differently weighted references.

| Actual member(s) | P2E2 | P13E2 | Training scope evidence |
|---|---:|---:|---|
| F1/a1024, F1/b2long_1024, F1/a1152, F1/b1152, F1/b1024_flip, F1/a1024_flip, F1/r0_1024, F1/r1_1280, F1/r1_1280_flip, F1/r1_1536, F1/r1_tiles_2x2, F1/b2long_1280 | 3.5 total | 3.5 total | All twelve actual candidate views are Train1400 in the pinned R14 asset index. |
| RT1400-1024 | 2 | 2 | R14 Train1400. |
| DEIM-Native-Final | 2 | 2 | R14 Train1400. |
| RF-native-Final | 4 | 4 | R14 Train1400, checkpoint ba464af6…, not the RFFull production route. |
| FullLocal-A | 4 | 4 | Train1400 W checkpoint 9c07f225…; “Full” describes the full-image/local window combination, not the training split. |
| R6, R7 | 0.5 each | 0.5 each | Candidate bytes 85b15e7c… / db7acf15…, Train1400 roles. |
| XFinal | 4 | 4 | Historical report confirms 1,400 train images, checkpoint 592ccd9c…. |
| C3 | 4 | 4 | Historical report confirms 1,400 train images, checkpoint cb8e887c…. |
| Best | 4 | 4 | R8 Best79, candidate a3e4af44…; Train1400, historical selection. |
| C4 | 4 | 4 | Exact R43 endpoint candidate 875e5e7a…, checkpoint ce9127da…, report 1,400 train images/no label overlap; not production C4Full120. |
| R45Final and R45Best | 2 each | 4 each | Original LT-DETR H600 candidate SHA c97cd7e6… / 47fb54e0… exactly match Train1400 inventory; manifest's full_r45_contract_validated is not a train-split flag. |
| ECDet | 2 | 2 | Actual parent is IRX Real Train1400 fixed E50, candidate 537443f9…, checkpoint 1eb8c454…. |
| Total original 25 | 38.5 | 42.5 | Difference is only R45Final/Best weights. |
| Native L E6 or one same-slot L alternative, plus fixed native B E10 | 2 + 2 | 2 + 2 | Both Train1400 (same approved c5447da8… Train1400 annotation identity). |
| Total 27 slots | 42.5 | 46.5 | No extra comparison arm or seat tuning. |

The previously separately named Clean1400‑25 / Mixed25 / REF26 come
from another experiment's source inventory and frozen fusion pipe. They
must not be reported as arms of this run, even though the present two
old IRX mature references also use models trained on the Train1400 split.
H600 was reused in historical scoring/checkpoint selection; exclusion
from model fitting is not the same as an untouched holdout. Standalone
full H600 E05 scoring does not involve any pool member.

Read-only evidence: actually loaded core.py SHA 59890746…; R14 index
037e8951…; r38/r39 fixed V16 spec 9a80707e…; recipes 1ff2d17f…;
frozen ecdet closeout pool settings bb2aeeeb…; independent Train1400
provenance cross-index 07dfbe9e…; R43 C4 report 6d0599f1…; C3 report
57069c4d…; B route e2d2f20d…. No new scoring, label access or inference
was used for this provenance audit.
