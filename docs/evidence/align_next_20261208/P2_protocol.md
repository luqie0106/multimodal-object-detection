# Conditional P2 execution contract

This is a prepared, single-arm diagnostic. It has not been launched. The worker is [p2_run.py](../../../research/align_next/p2_run.py); the systemd launcher template is [p2_unit.service.in](../../../research/align_next/p2_unit.service.in).

## Admission conditions

- P0 summary is complete, its overall screen passes, and its inherited-EMA continuation passes the treatment-specific H600 screen. P0's charged GPU total must match the command-line total.
- P0 control started from RGB Final60 and the verified mother's EMA counter, completed 1000 updates, and has valid training, export, and score receipts. P2 reads the mother's counter from its actual `last.pt`; it does not use the P0 control's final counter.
- P1 plan, feature, result, and completion receipts agree; all Train1400 features are present; `p2_increment_candidate` is true. The P2 worker adds the ceiling of successful GPU seconds to every retained `failure.json`/`attempts/failure-*.json` GPU duration, hashes those receipts, and verifies that sum against the required `--p1-total-gpu-seconds` argument. This prevents failed P1 attempts from disappearing from the global budget.
- The explicit P2 GPU budget must fit within `4320 - P0 charged GPU seconds - P1 cumulative GPU seconds`. The corrected 24-minute estimate is a planning estimate, not a separate cap. B1/B5 measured training and export durations must fit with a 15% admission margin plus the stop reserve.
- At launch, MemAvailable must be at least 6 GiB, memory PSI avg60 below 5, the GPU below 1 GiB, no compute process present, and no other active MMD service.

If a measured prerequisite or resource gate fails, the worker writes `skip.json`, `status.json`, and `exit_code.txt` with no training. Invalid or changing source receipts halt with a failure record.

## Fixed treatment

The only trainable bridge arm uses `X-fixed-tanh-uniform`: fixed gain 0.1, uniform sampling, and exactly zero offset weights/bias frozen before optimizer creation. The existing RPSB-v2 model construction loads RGB Final60 weights and the RPSB Final60 IR patch/projection lineage. The fusion projection remains zero-initialized, and the original v2 first-batch equivalence check must report exactly zero difference from the RGB mother.

The recipe remains 1000 optimizer updates, warmup 100, epochs 92/93, batch 2, BF16, seed 4702. The EMA begins at the mother's verified counter, the same counter used by the accepted P0 RGB control. The existing export produces Real/Off/Zero/Shuffle candidates; the existing v2 scorer compares them against RGB Final60 and the P0 RGB control. H600 remains diagnostic and cannot establish statistical equivalence or formal long-training admission.

## Launch template

After the primary agent confirms P0/P1 admission and supplies actual charged GPU totals, render the `@...@` fields in `p2_unit.service.in` into a user service under `~/.config/systemd/user/`, using the P1 successful wall time plus all retained failed attempts for `@P1_TOTAL_GPU_SECONDS@`. Create the ignored output log directory, then enable the existing TX Monitor generic pipeline collector for `mmd-align-next-p2-20261208.service` and its `status.json`. The launcher sends runner stdout/stderr directly to separate files and persists `exit_code.txt`. Start only with the primary agent's explicit P2 release; this file alone does not start a job.

The launcher keeps its own stdout/stderr under the ignored sibling `runs/research/align_next_p2_20261208-launch/`; stage logs, status, exit code and training/export/score receipts live in the ignored P2 run tree. The worker hashes source/runtime patches and calls the existing `archive_arm` function after scoring. It does not put checkpoints or prediction arrays in Git.
