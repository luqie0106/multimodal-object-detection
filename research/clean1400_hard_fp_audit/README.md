# Inspecting high-score distant objects in Clean1400-25

**Do not train on these H600 mistakes.** In a frozen scene-deduplicated
sample of 64 sign/car/light predictions far from annotations, 36 visually
look like plausible in-scope objects without a corresponding label, 13
are unresolved, 10 raise a class conflict or annotation-convention question,
four are clear non-target background/fixtures, and one likely mislocalizes
a represented instance. The sample is not a dataset-wide error estimate.
There was no model run, AP reevaluation, production change or access to
Test1000.

## Population and visual procedure

Clean1400-25, 600 images, 59,973 sealed S0 seats and 4,028 official GT;
600 stems form 364 reviewed R4 groups (not authoritative acquisition IDs).
Use the native E05-valid stable Top100. High means within-class score at
least the class 90th percentile, not absolute confidence: sign .0390,
car .3545, light .0996. A remote candidate has maximum same-class IoU
strictly below .10 and maximum other-class IoU strictly below .50.
Separate images with an annotated class from ones without. Select the
maximum-score row per group/stratum, randomize groups deterministically,
then fill the most constrained stratum first without using any group twice.
Target 14 each of class-absent and class-present, up to six same-score-cut
E05 one-to-one IoU .75 controls per class. The confidence, stratum and
overlap were hidden on the inspection views, though GT overlays were
necessarily visible. The increase to include at least 60 remote candidates
was locked before any visual examination. Five reviewed car groups lack
car GT in the remote pool versus four present groups; one absent group
overlaps another selected stratum, leaving four plus four. No threshold
was loosened or near frame substituted.

| Class | Remote absent/present | Suspected omission | Unresolved | Class / policy | Non-target | Probable location | Controls visually agree |
|---|---:|---:|---:|---:|---:|---:|---:|
| sign | 14 / 14 | 16 | 3 | 5 | 4 | 0 | 6/6 |
| car | 4 / 4 | 4 | 3 | 1 | 0 | 0 | 6/6 |
| light | 14 / 14 | 16 | 7 | 4 | 0 | 1 | 6/6 |
| all | 32 / 32 | 36 | 13 | 10 | 4 | 1 | 18/18 |

Sixteen of 32 class-absent and 20 of 32 class-present rows look like
missing objects. Null labels within an image are not evidence of a true
negative. 82 total groups: 32 held H600 novel scenes and 50 shared
(subset definitions from frozen R4). The 18 controls have higher
and larger typical predictions than the cases; they are review sanity
checks, **not matched causal controls or an estimate of reviewer
accuracy**.

All 82 pairs inspected in RGB and original IR, whole image and local
area. Used only selected members of the already local authoritative
Train2000 ZIP (164 ZIP CRCs, all original dimensions checked against
the ledger). All 82 original IR member byte hashes matched the previous
exact-image IR-only copy. Original views stayed local. No official labels
edited. One reviewer with paired imagery is not a consensus relabeling.
Classification ambiguity was deliberately distinguished from clear
background; the group threshold and remote condition largely exclude
ordinary boundary/scale differences on the same object.

## Examples and limits

- V79: printed standalone notice between two labeled signs.
  V42: printed sign panels fixed to an annotated street lamp;
  no sign annotation on the panels. V01 and V50 are other visible signs.
- V22/V60/V67/V69: recognizable indoor light heads/panels without
  matching light annotation; V08/V26/V40 show outdoor fixtures.
  V49 and V53: visible distant van, clearer in V49 / partly hidden by
  railings in V53, without a matching car annotation.
- V15/V54/V78 are physically visible objects/fixtures that are not signs,
  including a garden tube and a vented electrical box. V31 is a car
  false positive over known bin objects. Some other class rows are
  genuinely ambiguous, not safe negatives: V37/V55 back-facing signs,
  V59 signal housing, V80 camera-like fixtures versus a light.
- 17 of 64 remote rows and 3 controls were annotated with a visible IR
  border, alignment discrepancy or dark edge (11/5/1 remotely).
  They are contextual co-flags, not causes or measured modality utility.
  No row was assigned a primary sensor artifact solely because IR was
  dark. No convincing independent scale-policy root cause was confirmed
  in this deliberately far-geometry slice; V45 is provisional partial
  localization. Distant/occluded ambiguity stays unresolved.

## Why the old Crop Verifier is not a hard-negative test

We reconstructed its exact 1,603 B700 F_A feature-training rows from
pinned source, not a fresh detector or approximation. The old negative
was highest score per image/class with **all-class IoU below .10** and score
at least .05; the positive was same-class IoU at least .50. It used only
a frozen RGB 1.25x 224 crop, not paired visual adjudication. All H rows
here have official remote geometry, but overlap with other class can be
up to .50. Four sign samples here also fall below the old H query cutoff.
F_A and Clean/S0 scores have different calibration and case construction.

| Class | Old B pos/neg | Old neg same-class-present | Old neg median score | Old neg median scale | Reviewed H remote median score | H remote median scale |
|---|---:|---:|---:|---:|---:|---:|
| sign | 142/439 | 154/439 | .1689 | 31.1 | .0966 | 32.2 |
| car | 141/261 | 113/261 | .1217 | 34.0 | .5316 | 37.4 |
| light | 166/454 | 168/454 | .1242 | 42.2 | .3134 | 51.0 |

Scale is 1024 times the square root of normalized predicted area, not
native sensor pixels. Old B negative images carry a median 6/7/7 labels,
against 8/8/8.5 for this H region; the review was stratified to contain
exactly half present-class images. Old B positive median scales were
52.1/75.5/107.9; their negative-vs-positive framing imbalance is therefore
plausible, but it does not identify what the old model learned.
Different descriptors (RGB only, global mean, tight crop) did not see
most context in the wide qualitative panels.

Historical formal score, immutable old receipt (SHA256 229d00f0…):
60.48056 to 60.38272, -0.09784 pp (shuffle 60.32706); car -0.96569 pp
at class mAP. It penalized 911 rows. The new visual evidence explains
a plausible failure mode for treating all remote rows as negatives,
not a causal decomposition of that prior AP result. Its full supervised
and treatment logs are not part of this archive.

## Next decision

Do not fit now: no independently confirmed legal B700 hard-negative
labels exist yet. Stage one small B700-only double-review pilot,
rather than reinterpret Clean/H600. [Protocol and costs](B700_NEXT.md).
The preparation completed twice with identical files, 96 candidate
requests (32 per class; no group repeats), 323 same-class IoU .75
positive candidates (sign/car/light 102/117/104), and unchanged five
scene folds with zero group crossover. This is sample eligibility,
not any fitted result.

[index.csv](index.csv) includes reproducible prediction IDs and scene
keys. [review.tsv](review.tsv) holds de-identified observations keyed
to sample ID, no pixel/GT geometry. [sample.py](sample.py) validates
all cohort/cache hashes and reproduces the exact index.
