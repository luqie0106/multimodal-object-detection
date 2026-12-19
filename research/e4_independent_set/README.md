# E4 · Independent source-set decoding, neutral score/seat control

Implements §7 of report `fc44c011b562556168cecb81a8c274f406697782`.
Only the existing ORDINARY ECDet endpoint and its all-row, post-native
NMS70 cache. P2E2 and P13E2 use their exact sealed 25-source top-100
RealCredit tails. No new WBF, fusion, detector, weight changes or fitting.
Old ORD WBF and BYPASS are reported as **historical comparators**, not rerun.

- **REF**: unchanged saved S0 predictions; verify existing E05 points.
- **Append** (B₀): all valid ORD native donors; remove same-class near-dupes
  at .98 from every REF row, clip as historical R16; use .03×native score,
  strict frozen cutoff, original stable Top100. No second NMS. This assigns
  exact score and class positions and fixes displaced REF rows.
- **Singleton**: same positions, choose eligible unused ORD rows by
  standalone sum of best right-witness weight at each IoU threshold.
- **Set** (E4): same positions; use the true prior same-class sequence,
  including fixed retained REF, for exact weighted one-to-one matching with
  genuinely different RF-native-Final and LT-DETR R45Final side observers.
  Ten thresholds and family-normalized reciprocal ranks are fixed. Score
  ties use native score descending and original row ID. No selected row
  contributes its own witness. Sparse alternating search retains existing
  matched right nodes and finds the highest-ranked free reachable right.
  All sums are exact integers derived from harmonic denominators; arbitrary
  floating tie tolerances are not used. Test: each incremental score on
  110 deterministic random graphs equals an independent exhaustive full
  re-solve, plus scope-specific fixed-seat, duplicate and prefix fixtures.

Both pools' first 30 are included in the real study and project the full
600; refuse automatically if out of envelope. Both fixed predictions are
sealed/fsynced before any H600 label load. Retain all actual 12-class E05
mAP50–95, ten IoUs, same-fold and same-scene 600 paired intervals, 145/455
breakdown, exact competition rescue/damage and duplicates. Near/not-near
geometry is reported separately from real TP. Reuse existing compatible
metric code and fixed WBF trace to report selected ORDs outside pre200 with
unresolvable old identities separately. Candidate changes cannot alter
the score sequence, class-capacity allocation, REF retained rows or paid
seat count. The frozen source and per-class scores are not
fit or changed.

Formal cap GPU 0/CPU 1,080 core s/wall 1,440 s/RAM 4 GiB/disk 256 MiB/swap 0.
Existing detached native TX systemd single-CPU reserve, original CPU
watcher, original replay-heavy lock, independent signed source/READY.
**No live reserve, formal execution or queue adjustment during H2.**
No Test1000, SAM or production. Favor whichever simple or set mechanism
is supported by formal mAP50–95; a positive result only warrants a
separately reviewed 61.8-parent candidate and practical production budget.

## Cold deployment and remaining gate

The exact executable TX release is `aef72086863b82e36d0fb93ab915f71d7c2793ab`,
READY `4bcacccafca3886640c74ac8ef70e33fce69710ac179d43e38b187b3c070d621`.
On TX, the exact planned production Python imported the genuine official
historical matched scorer and its legacy source namespace. A Python audit
hook denied prediction archives, label files, evaluation images, model
weights and other payload opens during that cold command. Receipt
`cd52fb686ddc0bf05fa19428b35883163c0a698ab1dfcd635196a23290d60a8b`.
Three Mac fixture tests pass; no real images, weights or AP represented.
A prior unregistered preparation was retired rather than overwrite the
staged folder after discovering a legacy module-name collision.

The original CPU reserve accepts only its declared logical core range.
E4 admits only CPU 5 or 6 as the sole operator measures; CPU 13 is not a
valid reservation, even though it may be the SMT sibling of CPU 5.

Mac-local is missing 82.34 MB of exact ORD ledger, 16.08 MB of prepared
R45Final LT, 5.54 MB of exact mature REF and the original guarded TX scoring
contract. No transfer was made from the training SSD. Only a genuinely free
and reviewed TX resource window may run the official H600 job; it is not a
dependency or a concurrent sidecar of H2 or any active approved GPU job.
