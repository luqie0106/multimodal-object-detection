# B700 legal supervision proposal: positive support vs confirmed hard negatives

**Only preparation was executed. No new fitting, inference or formal scoring.**

## Candidate review, already executable

Run python3 prep_b700.py prepare ROOT NEW on the existing original
B700 F_A and Train1400 plan snapshots. The exact old detector weights
are not required. Code verifies approved prior files by SHA, reconstructs
the 1,603 original B descriptor indices (91a32a6b… prefix digest),
selects 96 scene-unique review requests, and emits 323 known positive
candidates with same-class IoU >=.75. Positive candidates are not
confirmed hard-negative reviews. Within each class choose the top half
of original pseudo-negative confidence and reserve up to 16 each
below and at/above 32 normalized scale units, balancing existing folds.
This scope was chosen on legal source assets only. No H data input to
this command. Candidate manifest digest 81b88719…, five fixed folds
copied from Train1400 and no scene leakage.

Two independent reviewers see original paired RGB/IR, full context plus
the 224-feature region and GT separately, blinded to score and detector
identity. Only clear visual background/non-target or a confirmed different
class under the competition definition qualifies. A possible unlabeled
true target, uncertain convention/extent, disagreement, occlusion,
registration artifact or insufficient evidence is excluded from the
negatives. Inspect group overlaps before fitting from each fixed fold.
Seal via python3 prep_b700.py seal WORK reviewer1.tsv reviewer2.tsv NEW.
Coordinator separately binds the two files to distinct reviewers.
No candidate chosen from this H audit can enter the files. Scarce support
(<12 confirmed negatives for any class or <3 populated folds) means hold
and report, not relabel ambiguities or expand the sample.

## If subsequently approved

Compare unchanged REF; positive-only cosine prototype P; P + equally
sized original heuristic negatives; and P + independently verified hard
negatives. The last two hold positive support, feature type, model capacity,
score formula and number of negatives fixed. Choose heuristic controls
within each training partition using the same class, 32-scale bins,
within-B rank bin / class presence where available; report any matching
shortfall rather than changing the classifier post hoc. Each scene group
has equal aggregate weight within a class; same features/no mixed source.
Fit one centroid per available class/polarity on the normalized 384-vector
per training fold. Use cosine to P alone or cosine-to-P minus cosine-to-N.
Use fixed 5th/50th percentiles of training-only scene-leave-out positive
scores as risk calibration and freeze, with a no-score-change fallback
if percentiles tie. Reuse old bounded penalty
s' = s - .5 max(s-.05,0) clip((Q50 - margin)/(Q50 - Q05),0,1).
Never change boxes, categories, original seats or then NMS. An experiment
may be frozen separately before approval; no combing through H choices.
B held-fold reads signal beyond heuristic labels and changes on assessed
positives; H-REF identity and overall AP count, high-IoU TP/FP loss and
per-class evidence after the only locked transfer.

The immutable old descriptors are 3,613x384 float32, feature digest
1599f45d890ed55b0b7d310df0228472c4fcd25981365bdf8fdbd370a6fb19c7,
feature seal 0529653ab4b5e9517122987d185e7872f4ed4aa2cf02e1c0f75d3356dcd24b0c.
Source row digest e9d33568dd960bdc07237d5ce05412264464570553f6bb0b5eea0f34358753dc.
Use only the first 1,603 for fitting after exact hash/identity checks,
last 2,010 are the old label-free fixed H600 deployment menu, used only
once for research AP using the original score transformation and full
reference local evaluation. H600 is previously studied and a transfer
check, not independent confirmation. B700 1,603 rows were originally
selected with GT, so their out-of-fold predictions cannot provide an
honest whole-B700 AP. Whole-B700 AP would require full no-label descriptor
coverage, not authorized here. Do not assume IR scoring benefits: original
bank only has RGB; IR on the legal review is second-view adjudication,
and a future IR head would need its own blinded experiment.

Observed Mac prep user CPU 0.43s across a repeat, no GPU; the full
82-case visual inspection was an independent Mac-only task. Budget
request for B confirmation: two human reviewers ~30–45 min each, raw
subset rendering and checks <=6 CPU core-min, 12 active wall min,
RAM<=2 GiB, GPU0. The later conditional fits + locked replay, if
authorized, plan <=8 CPU core-min / 15 active wall / RAM3GiB / disk.3GiB
and GPU0, because no features are extracted and the earlier scored
three-arm result reused the same 2,010 H rows. Hard negatives not
confirmed here. Only consider a real mAP gain against both REF and
the equal-dose heuristic arm; association alone, visual examples and
offline AP are not leaderboard evidence.
