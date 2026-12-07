# Bounded joint production-recipe evaluation

This follow-up reuses the completed R45 V35–V38 baselines and single-endpoint add4 scores. All numerical work runs on tx with existing H600 caches and frozen scene-fold quality heads. No detector inference, fitting, Test1000 tuning or dependency installation is part of this experiment.

The maximum is 22 new H600 arms, fixed before execution:

1. Four bases × `R45 Best2 + Final2` and `Best4 + Final4` (8). The first keeps the R45 family budget equal to the existing single-endpoint add4 controls; the second measures a doubled family budget separately.
2. For each base, select its highest-scoring existing single endpoint or declared dual endpoint (ties favor lower total weight), then compare `+1024 Last1 + A0_1` and `+1024 Last1 + B3_1` (8). The auxiliary budget is always 2. A0 and B3 occupy alternative slots, because B3 already incorporates A0 information.
3. For V36/V37 only, pair the B3 combination with the original Final2 slot replaced by cached CPU `actual` and `biasfix` from the same checkpoint (4). Compare fix against actual directly. V35/V38's earlier Final-to-Best donor experiments are not treated as production Best repairs.
4. V35 only: test the already proposed AVG `tau=.05, cut=.001` on its selected R45-only composition and on the better of its two auxiliary combinations (2). Their `.001` controls already exist. No other threshold or weight ratios are searched.

Every newly completed arm is scored immediately with the unified H600 scorer, then receives prediction and result hashes and an exit receipt. Full per-class and per-IoU metrics are retained. Joint effects are measured against the actual matching R45 control, not by adding historical gains. Previously completed controls are hash-verified and reused; real-image replay checks verify the optimized candidate loading against their exact saved outputs.

Execution: attempt01 stopped before any arm was scored because two archived-report paths in the initial asset manifest were unavailable. Their identical-SHA original reports were verified and the paths corrected. Attempt02 reuses the five already prepared streams via local hard links; completed preprocessing and historical scoring are not repeated. Both attempt snapshots are retained on tx.

R45 enters only through WBF. The existing native C4/Best alternatives, witness inputs, head feature order, NMS90 and Top100 policy stay consistent with the original recipes. Adding streams changes the actual weight denominator, including the scaling of native alternative scores. Biasfix changes only the declared Final2 source for V36/V37. Four worker processes may handle independent images, each with one numerical thread; Linux schedules them without fixed affinity or CPUQuota, with nice19 and idle I/O.

Final delivery identifies a small priority set for differences in base composition, endpoint selection bias, auxiliary mechanism and inference cost. The user's subsequent authorization also retains all other measured positive recipes as exploratory options, with their actual increment over the selected R45 control shown explicitly. Best checkpoint selection, recipe selection and the V35 threshold choice all use historical H600 information. Diagnostic H600 uses the no-Full proxy and OOF heads; production restores the existing Full parent and uses the existing full deployment head. Production-cache readiness is listed separately from H600 results, and no automatic competition submission is made.
