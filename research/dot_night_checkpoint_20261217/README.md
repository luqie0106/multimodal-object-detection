# 2026-12-17 MMD night handoff

[Runtime summary and receipt fingerprints](runtime-summary.json) covers completed production results and admission stops available at snapshot time. The competition outcomes are user-reported display scores, not hidden precision or measured deltas. R/T used separate cached recovery paths; their reported resource counters include first attempts. Research and competition outcomes are separate.

## Fixed implementations and admissions

- VP12 production and late fusion: `cf5d51d`, `db467c3`.
- IR-Bag independent production and cached recovery: `4bcf53f`, `fd057d1`, `26be904`.
- Second view: `d7fd500`; results in the summary above, no dual-pool gain.
- H2-DETR: `ef6ca58` (EMA recovery including first failure), `6ce4c0d` (production preparation).
- QF-DETR: `c958031`.
- Co-DINO: `e06ec0b` (dynamic memory), `4caea53` (fault isolation).
- NRF and MTPD: `f8e2378`, `f37e89c`. Their final experiments are not included in this snapshot.
