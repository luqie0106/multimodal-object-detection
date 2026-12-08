# Cross-modal handoff execution, 2026-12-08

This execution inherits Claude's completed study. No broad literature search or repeated synthetic/registration CPU experiment is planned. All numerical work runs on tx; Mac is used for editing, SSH and reading reports. Train1400 is the probe corpus; H600 is a fixed diagnostic evaluation only; Test1000 and online scores are excluded.

## Preservation and production admission

Claude's local uncommitted files were audited and preserved in commit `9661d35`, pushed to the personal origin research branch. See `evidence/align_20261208/PRESERVATION.md`. Original tx temporary directories are additionally backed up in the ignored persistent run tree. Existing production files and other worktrees are preserved.

Final60 production persisted exit 0. RPSB-v2 completed exit 0, including actual B5 and X1 train/export/score/archive artifacts. Full mode scores and original receipts are retained under `evidence/align_next_20261208/v2/`.

## P0: predeclared causal controls

Hypotheses: short continuation degradation can arise from trainable weight updates, EMA reset and its changed temporal weighting, BN running statistics, or export/evaluation protocol differences. EMA is not assumed to be the sole cause.

1. Re-export the fixed RGB Final60 EMA through the current inference protocol and compare existing candidates and scores. Compare decoded content separately from gzip container hashes.
2. Replace C0 BN running means/variances/counters with the mother's corresponding buffers, leaving all learned parameters fixed.
3. Evaluate the single predeclared midpoint interpolation (alpha=0.5), as a weight-space diagnostic. Do not search interpolation coefficients on H600.
4. Run the original C0 recipe with lr=0 to preserve learned parameters while allowing the original BN/EMA lifecycle.
5. Run the original C0 recipe with the mother's EMA update count and matching EMA configuration/state inherited. Preserve other training parameters and data order.

After each arm, export, score and archive before the next arm. Track raw state as well as EMA state when practical: a slow inherited EMA may retain the mother even when raw weights degrade. Recovered EMA AP alone does not prove the raw training recipe is healthy.

The inherited screening rule is an absolute point difference <=0.3 pp from the mother and paired scene-bootstrap 95% CI containing zero. This is only a continuation-protocol screening rule; it is not a statistical equivalence test or sufficient formal long-training admission. If the BN and inherited-EMA controls do not recover, stop expanding the short-training family.

Verify the quoted EMA effective sample sizes from the actual decay formula, checkpoint update counters and finite-horizon weights. Distinguish final 1000-update EMA from the 700-update epoch-boundary `last.pt`.

## P1: frozen-feature increment probe

Predeclare the split, feature/ROI extraction, preprocessing and linear probe configuration before evaluating. Use scene-separated Train1400 train/validation groups, fit preprocessing only on training samples, and report held-out performance. Required comparisons: RGB, IR, RGB+real IR, RGB+cross-scene shuffled IR, RGB+zero IR, and equal-dimension/parameter RGB control. Measure object/background discrimination, 12-class target classification, and RGB-hard target subsets. Include an ROI expansion sensitivity to expose cropping/alignment false negatives.

Use paired scene-bootstrap differences. The inherited continuation screen requires positive lower CI bound for real versus shuffled IR on a primary semantic task and no negative small-target point difference. Report real versus equal-capacity RGB too. Any positive result is limited to the measured protocol; multiplicity and representativeness constrain formal admission. A CI containing zero is inconclusive, not proof of equality.

A negative result only limits linearly readable incremental information in these frozen features and ROI protocols. It cannot reject all IR approaches. P0-B's reliable local correspondence subset is only 28.5%, and 6d global reliability only 37%; observable matches have selection bias. Global alignment is lower priority, while lightweight local cost-volume matching remains a future candidate.

## P2: conditional and budgeted

Execute only after both P0 and P1 screens pass and remaining measured budget admits the full arm. Real-versus-shuffle positivity alone is insufficient if shuffling merely damages RGB performance: inspect the real-versus-RGB and equal-capacity RGB contrasts before calling the effect incremental. If real fusion does not exceed RGB or the equal-capacity RGB control is clearly better, incremental IR information is not established for P2 admission. Fixed offset=0 and fixed small gain (0.1), zero-initialized residual projection and verified RGB-mother equivalence. Use the repaired RGB-only continuation as the equal-budget control. Compare real/off/zero/shuffled IR at fixed export and scoring settings. No additional gate/activation grid or formal long training.

Corrected estimate: approximately 9 minutes training plus 15 minutes export, or 24 GPU minutes total, before CPU scoring. The total authorization is 4320 GPU seconds; count the full wall time of GPU-stage processes conservatively, including setup and exports, and record failures too. Reserve budget before launch, enforce stops, and report a skip if prerequisites or budget fail. Estimates do not constitute measured consumption.

Use systemd independent of the Mac connection, separate stdout/stderr logs, persisted exit codes and the existing tx-monitor protocol. Check MemAvailable, memory PSI, swap and competing GPU tasks at stage boundaries. Keep actual runs, feature caches and checkpoints outside Git.
