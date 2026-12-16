# DC-R execution seal

- Approval `Sentinel_1063d2e86ebc81918bed77e0333e5c88`; frozen protocol `9423ebcf20ff2d55f6b2872e93fca25d6a9c9001`.
- Only D/V, 700 paired updates each, A700 train/B700 terminal read; frozen REAL-A and F_A. Native donor rows are F_A, REAL-A, R_A and D_A only. No external weights, H600 or Test1000.
- The only D/V difference is the center subtraction on the same initial 32-channel depthwise kernel. Identity checks compare native logits, boxes and post rows on eight fixed A700 images with both precisions. First 20 and first 32 are inside the original budget. Frozen parameter and buffer hashes are checked at the training end.
- FIFO stage `mcf-dcr-20261216a` depends on actual terminal `k-ecdet1400-realhs-20261216a`. Existing held tasks and priorities are untouched. One transient user systemd service with the existing cooperative GPU lock. CPU score runs after release, still in the same serialized stage. Receipt separates scientific STOP and ENGINEERING_STOP. No auto retry or escalation.
- Primary compares D versus V, F0, REAL-A fixed three-family mAP12 with all frozen margins, confidence intervals and folds. AP90, AP95, formal rescues/damage and candidate-origin evidence are recorded only as risks/diagnostics.
- Existing CF-MRC train configuration/data registration, R20 fold, WBF trace, E05 matching and R22 scene bootstrap machinery reused. New bootstrap draws use the proposal's fixed seed and count. No phase-specific course eligibility assumptions drawn from other competition rules.
