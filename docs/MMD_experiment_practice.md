# Experiment notes for MMD

Use the sections relevant to the work. The approved experiment defines its budget, scientific variables and acceptance conditions. Existing evidence carries forward for unchanged components.

## Experiment design and evaluation

A short screen should distinguish the proposed mechanism from a plausible alternative at reasonable cost. For causal comparisons match initialization, update budget, schedule, seed policy, data order, augmentation, optimizer, precision, EMA lifecycle and evaluation except for the intended variable. Account for any extra training. Extending a short schedule can change the treatment.

Verify changed data interfaces against image identities, dimensions, coordinate conventions, class mapping, channel order and geometric transforms. Unique keys allow different traversal orders. Align identities and use the evaluator's canonical order where ties or positional semantics matter. Preserve legitimate native conventions, including masks and numerical variation.

Keep the research protocol fixed, including confidence floor, NMS, candidate limits, pool composition, weights and evaluator. Do not rescue a negative comparison by refitting heads, sweeping thresholds or moving a gate. Address the relevant strong pool when assessing deployment value. Report the baseline, signed differences and uncertainty. Distinguish development and held-out results, complete scoring and subset probes, and goals such as adding a stream versus replacing a fixed slot. An extra TP on a GT with new coverage alone does not identify which source caused it.

## Training and recovery

Use eligible official pretrained weights for new architectures unless another initialization is authorized. Confirm the intended weights actually loaded into the training model, including coverage and changed heads. No silent random fallback. Initialize EMA from that model. Fresh training from EMA starts with compatible fresh optimizer state.

Check the actual entrypoint's trainable and frozen parameters, optimizer groups, effective update budget and approved precision where these change. Preserve autocast, loss dtype, clipping, scheduler and EMA semantics. A known failed precision mode must not silently become the default. Detect unexpected non-finite losses or gradients before unsafe updates. Never conceal faults by substituting values. Rejected updates cannot advance EMA or successful-update counts.

For a new training path, establish a real forward, backward, effective update and usable checkpoint-to-native-inference and scoring path. A representative bounded run through the native entrypoint often covers these together. For expensive runs, verify material resource risks, stage transitions and recovery at the promised granularity. Save model, optimizer, schedule, scaler, EMA, random and sampling state as applicable. State whether the cursor supports mid-epoch recovery. Preserve continuous fixed-Final training and recoverable checkpoints. Never silently reload Best. Distinguish restoration of required state from bitwise trajectory equality.

## Distillation and architecture changes

Verify teacher lineage, data eligibility, class semantics, independent families, shared views and query alignment. Preserve matching, loss direction, normalization, detachment, coverage gates and native supervision. Mask invalid candidates without changing unrelated query identities or GT denominators. Sparse Top-K responses are incomplete distributions. Duplicating a teacher gives no independent consensus. Reuse verified caches when downstream readers or scoring fail.

For activation or architecture work, inspect the operator that actually runs. Separate local derivatives, task gradients, perturbation size and measured AP. Test the mechanism against an informative control.

## Remote execution, production and handoff

The Mac normally coordinates development. On the compute host, establish the effective executable, environment, revision, inputs, initialization, configuration and capacity. Use verified environments, unique output paths, the approved queue and shared GPU lock. Use systemd or another approved persistent runner for long jobs. On Windows SSH, redirect stdout and stderr to separate logs and keep progress bars off the connection.

Respect serial dependencies in approved contracts. Where each arm requires training, export, unified scoring, fixed-pool evaluation and recording, finish those requirements before the next dependent arm. Preserve failures and stop invalid downstream work. Independent authorized work can continue. Reuse completed checkpoints, exports and scores after downstream repairs.

Verify ownership of detached jobs and distinguish queued, running, failed and complete. Keep monitoring proportional to the request. Use measured throughput for estimates when available. For production, verify complete inference, recipe and artifact identity, output format and submission protocol. Protect prior deliveries.

Record the experiment purpose, effective settings and source, initialization, split and scoring identity, completed budget, exit status, resource use, results, limitations and actual artifact locations. Reuse existing records. For active work include the service, logs, monitoring command and recovery point.

## Reviewing a change

Tie each finding to a triggering condition, evidence, real impact and proportionate fix. Include needless work and invalid blockers in the review. If using severity labels, P0 means a demonstrated material blocker, including a false gate blocking correct execution. P1 means a credible material risk to address before the affected stage. P2 means a genuine non-blocking limitation. Harmless path, metadata or serialization differences need no finding.
