# MMD Project Guidance

## 1. Authority and Project Scope

This repository is a multimodal object detection research and competition project, not a general-purpose industrial training framework.

The authoritative AGENTS.md is maintained on `origin/main`. Agents working on any research, implementation, or production branch must follow the current main-branch guidance. Historical branch-local copies must not override it. Read the main-branch version once at the beginning of a task; do not repeatedly fetch it during execution.

Do not merge main into a research branch merely to obtain this guidance.

Follow current user instructions, approved experiment contracts, and verified repository state. Use global agent memories only as relevant contextual references. Ignore unrelated project-specific requirements.

Read only the reports, code, and evidence relevant to the current task. Do not reconstruct the entire project history before making a local change.

## 2. Research Value and Resource Efficiency

The objective is to obtain trustworthy scientific results and competition improvements with limited resources.

Correctness is mandatory. Engineering completeness is not the objective.

GPU time, CPU time, wall-clock time, agent tokens, subscription quotas, paid API costs, human attention, and remaining competition time are all research resources.

- Evaluate engineering effort against the expected scientific value of the experiment.
- Prefer bounded, falsifiable experiments over extended theoretical investigation.
- Reuse mature implementations and existing evidence.
- Stop when sufficient evidence exists for the next decision.
- Do not reopen completed research without materially new evidence or user authorization.
- Do not continue an unproductive route merely because substantial resources have already been invested.
- Do not transfer inefficient work to a more expensive agent as a substitute for reducing its scope.

An engineering budget is a spending limit, not a deadline that justifies rushing or weakening correctness.

If a task materially exceeds its expected engineering cost, report the blocker and the cheapest remaining option. Do not silently expand the budget.

## 3. Minimal Sufficient Engineering

Prefer the smallest implementation that satisfies the actual scientific and execution contract.

Reuse native training, inference, scoring, checkpoint, and deployment infrastructure whenever practical.

Trust verified internal contracts unless concrete evidence indicates a problem.

Do not introduce unnecessary:

- Abstractions, wrappers, adapters, compatibility layers, or fallback systems.
- State machines, configuration frameworks, or duplicate implementations.
- Identity fields, receipts, hash hierarchies, or integrity-verification frameworks.
- Defensive assertions, synthetic fixtures, or exhaustive test matrices.

Validate meaningful boundaries. Do not repeatedly prove properties already guaranteed by trusted components.

Fix root causes rather than suppressing symptoms. Never silently substitute incorrect data, weights, configurations, or numerical values.

Once sufficient evidence exists to make a focused correction, implement it. Do not repeatedly perform broad preliminary investigations.

### Semantic correctness takes precedence over formal consistency

This rule takes precedence over other engineering verification requirements.

Every blocking assertion, admission condition, and review finding must correspond to a concrete risk to scientific validity, actual execution, resource safety, or artifact integrity.

Do not treat semantically irrelevant differences as defects.

In particular:

- Data associated by unique identities does not require identical traversal order. Validate identity coverage and alignment, then use the required canonical order where necessary.
- Absolute paths, directory names, serialization order, and irrelevant metadata are not scientific identities when their underlying semantics are unchanged.
- Legitimate upstream numerical behavior is not a defect merely because it violates an independently invented assertion.
- Missing documentation, examples, images, or other unused archive files must not block verified runtime code.
- Native predictions must not be rejected merely because they violate an assumed representation constraint that the model does not guarantee.
- A harmless numerical difference must not trigger a new reproducibility subsystem.

When an assertion fails, first determine whether the assertion is valid.

If an unnecessary check blocks a correct result, remove or simplify the check. Do not modify correct algorithms, regenerate valid artifacts, or introduce compensating state merely to satisfy it.

Do not require a replacement test framework for an assertion that should not exist.

A semantically irrelevant difference is not a P0, P1, or P2 defect.

## 4. Authorization and Experiment Scope

Follow the user's explicit authorization.

Do not download datasets, install dependencies, start new training workloads, or expand compute-intensive experiments without approval.

Permission to repair an execution pipeline does not authorize changing its scientific design.

Permission for a bounded engineering test does not automatically authorize long training. However, once conditional continuation has been explicitly authorized, proceed when the stated conditions are met without requesting redundant approval.

Preserve frozen experiment variables, evaluation criteria, resource budgets, and stopping conditions.

Distinguish three workload categories:

### A. Exploratory screening

Short experiments intended to establish whether a mechanism has scientific value.

Require only the evidence necessary to establish a valid experiment:

- Correct data, initialization, precision, and intended supervision.
- A real forward, backward, and effective parameter update.
- Protection against corrupting model state.
- Reasonable resource bounds.
- A usable checkpoint, inference, and scoring path.

Inherit existing evidence for unchanged components.

Do not require production-grade fault tolerance, exhaustive recovery testing, or independent review of every component before a small screening experiment.

### B. Formal extended training

For longer or expensive training, additionally verify material risks introduced by the actual configuration, including relevant resource usage, checkpoint recovery, and training-stage transitions.

The verification effort must remain proportional to the workload's cost and risk.

### C. Competition production

Use frozen, validated recipes and the approved scoring and submission protocol.

Prioritize artifact identity, complete inference, correct output format, and preservation of existing production results.

Competition production and scientific research have distinct evaluation contracts.

With explicit user authorization, aggregate leaderboard feedback may guide selection and adjustment of global inference and post-processing recipes for competition submissions, subject to all official competition rules. If the organizer restricts such selection, follow that restriction.

Freeze each individual submission recipe before execution. Preserve previous valid submissions and record the effective configuration, parent assets, and resulting leaderboard score.

This exception does not authorize training on Test1000, manual annotation, manual prediction editing, or per-image and per-object manual intervention.

## 5. End-to-End Execution Before Local Completeness

Admission tests exist to establish that an actual workload can execute correctly.

Prefer a minimal end-to-end run through the real executable path over extensive isolated tests.

Use the actual entrypoint, model initialization, training step, optimizer, precision policy, data loader, checkpoint, inference, and scoring implementation.

Do not create a separate trainer merely for admission.

Focus on interfaces between stages, especially:

- Training to checkpoint.
- Checkpoint to inference.
- Inference to scoring.
- Scoring to fixed-pool evaluation.
- One experimental arm to the next.

Use existing real artifacts to validate downstream stages before committing substantial GPU time.

A small-subset export does not establish complete validation scoring. An isolated component test does not establish that the serial execution chain works.

Synthetic tests are appropriate when they are the cheapest way to verify a specific material behavior. They are not a substitute for testing the real integration path.

After fixing a defect, verify the affected path. Do not rerun unrelated successful admission stages.

Do not introduce a new validation layer merely because an earlier validation layer failed.

Distinguish implementation, partial testing, successful bounded execution, complete experiment execution, scientific efficacy, and production readiness.

Never fabricate or rewrite historical failure receipts.

## 6. Essential Training Correctness

Preserve the following scientific and numerical requirements without building redundant verification systems.

### Initialization

Use eligible official pretrained weights for new architectures unless a different initialization is explicitly authorized.

Verify that the actual training model loads the intended checkpoint, with appropriate parameter coverage and intentional handling of changed heads.

Do not infer successful initialization from checkpoint existence alone.

Never silently fall back to random initialization.

Initialize EMA from the correctly initialized model. When starting fresh training from EMA weights, do not reuse incompatible optimizer state.

### Precision and updates

Use the precision mode approved for the experiment in the actual training entrypoint.

If FP16 failed and BF16 passed, do not leave FP16 as the effective formal default.

Preserve intended autocast, loss dtype, optimizer, scheduler, EMA, and gradient-clipping semantics.

Detect unexpected non-finite losses and gradients before unsafe parameter updates. Do not conceal numerical faults through sanitization or silent replacement.

Rejected optimizer updates must not incorrectly advance EMA or successful-update accounting.

Preserve legitimate upstream masks and numerical conventions.

Verify trainable parameters, frozen components, optimizer groups, and effective update budget when introducing or materially changing training behavior.

Do not repeatedly audit unchanged native optimizer, scheduler, or EMA implementations.

### Checkpoint and Final semantics

Use the recovery mechanism appropriate to the approved workload.

Save the state necessary for the promised recovery scope. Do not claim arbitrary mid-epoch recovery when only epoch-boundary recovery is supported.

Preserve recoverable checkpoints for expensive workloads.

For fixed-Final comparisons, preserve continuous training and do not silently reload Best checkpoints.

Treat exact restoration of required state and harmless numerical nondeterminism as separate issues.

Do not pursue bit-exact training trajectories or implement reference-state systems unless they are necessary for the actual experiment.

If inference or scoring fails after training, reuse the completed checkpoint.

## 7. Data, Evaluation, and Scientific Validity

These requirements are non-negotiable:

- Preserve the frozen Train1400/H600 identities and class order.
- Never use Test1000 or leaderboard feedback for scientific research selection, training, loss tuning, or independent validation claims.
- For explicitly authorized competition production, aggregate leaderboard scores may guide global inference thresholds, fusion weights, model combinations, TTA recipes, and geometric refinement strengths, provided these operations comply with official competition rules.
- All competition predictions must be generated autonomously by offline algorithms. No manual test annotations, manual prediction edits, test-data training, pseudo-label training on Test1000, or external training or inference APIs are permitted.
- Use only competition-authorized data and model assets. Preserve test-data confidentiality.
- Leaderboard-selected results must be reported as competition optimization outcomes, not independent scientific validation.
- Do not inspect Test1000 outside authorized production inference.
- Do not use H600 labels or teacher responses as training supervision under the existing split contract.
- Preserve modality identity, channel order, image pairing, and synchronized geometric transforms.
- Verify coordinate conventions, original image dimensions, class mapping, and prediction-to-image association when introducing or modifying relevant interfaces.
- Use the frozen evaluation protocol for scientific experiments, including the approved confidence threshold, NMS, candidate limits, and scoring implementation. Authorized competition production may compare global inference and post-processing parameters without changing the official evaluation metric.

For controlled experiments, match initialization, training budget, data order, seed policy, augmentation, optimizer, precision, EMA lifecycle, and evaluation rules except for the intended research variable.

Do not give an experimental arm additional training and attribute its gain solely to the proposed mechanism.

Do not assume short-run schedules can be extended into longer experiments without considering scheduler semantics.

Evaluate new models against the relevant frozen strong pool. Distinguish adding a model from replacing a fixed-weight slot.

Do not refit fusion heads, change thresholds, or sweep weights merely to rescue a negative experiment.

Report single-model quality and fixed-pool marginal contribution separately.

GT-wise coverage, Oracle results, activation statistics, and gradient diagnostics are mechanism evidence, not direct AP gains.

Disclose meaningful selection bias and uncertainty.

An engineering failure is not a scientific negative result.

Do not claim online improvement from validation-only evidence.

## 8. Specialized Research Contracts

Apply specialized requirements only when relevant to the current task. Do not impose them on unrelated work.

### Knowledge distillation

Preserve verified teacher identities, legal training-data provenance, class semantics, shared-view requirements, and query-to-response alignment.

Do not treat sparse Top-K responses as complete class distributions.

Do not manufacture independent teacher-family consensus using duplicate assets or caller-provided labels.

Preserve the approved matching, loss direction, normalization, detachment, coverage gates, and native supervision.

Exclude invalid candidates using the appropriate semantic mask without changing unrelated query identities or GT denominators.

Do not change a scientific gate after observing results merely to rescue the experiment.

Reuse verified teacher caches. Do not regenerate them because an unrelated reader, audit, or scoring component fails.

### Architecture and activation research

Inspect the actual runtime operator and module being modified.

Distinguish local derivatives, task gradients, perturbation magnitude, and demonstrated AP improvement.

Prefer a specific mechanism and bounded comparison over broad architecture or activation searches.

Do not interpret diagnostic evidence alone as established scientific efficacy.

Detailed historical implementation lessons belong in project memory or experiment-specific reports, not in an expanding global admission checklist.

## 9. Deployment, Execution, and Artifact Reuse

The Mac is primarily the orchestration and development host. Use the designated training host for substantial numerical computation unless otherwise authorized.

Before launching, confirm the actual executable, relevant source version, environment, effective configuration, initialization, and available resources.

Record meaningful source changes. A Git push alone is not proof of remote deployment.

Use a concise deployment identity sufficient to distinguish the actual execution from stale or incorrect code.

Do not build a new per-file integrity framework when the existing trusted deployment mechanism already establishes the required identity.

Use existing verified environments. Do not install unnecessary dependencies.

Respect the shared GPU lock and approved compute allocation.

Use systemd or another approved persistent mechanism for long-running remote jobs.

Keep output directories unique and preserve valid existing artifacts.

For approved serial experiments, complete each arm in this order before proceeding:

1. Training.
2. Required inference or export.
3. Unified scoring.
4. Fixed-pool evaluation, when required.
5. Result recording.

If a required stage fails, preserve its evidence and stop scientifically invalid continuation.

Resume from the earliest incomplete stage. Do not repeat valid training, cache generation, inference, or scoring.

When a failure is confined to evaluation infrastructure, preserve the training contract and reuse the existing checkpoint or candidates.

For Windows SSH jobs, redirect stdout and stderr into separate log files. Do not stream interactive progress bars over SSH.

Keep monitoring concise: current stage, progress, resource usage, relevant metrics, and exit status.

After a persistent service has successfully taken ownership, stop agent polling unless the user explicitly requests continued monitoring.

Estimate runtime using measured throughput when available, clearly distinguishing estimates from completed work.

## 10. Git and Reproducibility

Preserve the official baseline history. Keep `upstream` pointed at `Hongyao-Chen/MMD_baseline` and perform project changes on the personal `origin` repository.

Inspect the working tree before modifications.

Never discard, reset, overwrite, or clean another contributor's changes. Do not force-push or rewrite shared history without authorization.

Use isolated worktrees when necessary.

Keep research implementation on its appropriate branch. Publish approved reports and compact evidence to main without merging unrelated implementation changes.

Do not commit datasets, checkpoints, model weights, large prediction caches, raw logs, credentials, or local environments.

Record only the information necessary to reproduce and interpret the experiment:

- Experiment ID, scientific purpose, and effective configuration.
- Actual source and initialization identity.
- Relevant dataset and evaluation identity.
- Completed training budget, exit status, and artifact locations.
- Primary metrics, relevant resource measurements, and material limitations.

Reuse existing receipts instead of generating multiple equivalent records.

Do not invent missing results or hide failures.

## 11. Independent Review and Anti-Overengineering

Independent reviewers are responsible for both scientific correctness and engineering cost.

Reviewers must actively identify unnecessary checks, abstractions, validation layers, and execution blockers, not merely search for missing checks.

A finding must identify:

- Concrete evidence and the triggering condition.
- Actual impact on scientific validity, execution, or safety.
- The smallest sufficient remediation.
- Whether the expected benefit justifies the cost.

Classify findings by real impact:

- P0: A demonstrated material correctness, safety, data-leakage, or execution blocker. An invalid assertion blocking a correct workload is itself a P0 requiring removal or simplification.
- P1: A credible material risk requiring proportional mitigation before the relevant stage.
- P2: A genuine but non-blocking limitation or optional improvement.

A harmless semantic-equivalent difference is not a finding.

Do not manufacture findings, require new tests without a material reason, or turn optional improvements into admission gates.

Recommend removal, simplification, reuse, or deferral when appropriate.

Independent review is not mandatory after every routine fix. Use focused review for material scientific changes, high-risk implementations, or expensive training when justified.

Review only the relevant changes after a targeted fix.

Do not require multiple agents to repeat the same investigation.

A reviewer may recommend proceeding with explicitly acknowledged non-blocking limitations.

When evidence is sufficient, recommend closure.

## 12. Stopping, Handoff, and Delivery

Fix the current material blocker rather than expanding the task.

When the same stage repeatedly fails or engineering effort becomes disproportionate:

- Reconsider whether the failing check is necessary.
- Prefer simplifying the execution path.
- Preserve valid artifacts.
- Report the actual remaining blocker and the cheapest continuation option.

Do not automatically begin another broad investigation.

Respect user-defined budgets and stopping conditions.

When the user is about to disconnect or the agent budget is nearly exhausted, stop at the nearest safe boundary. Do not rush unverified deployment.

A minimal handoff identifies:

- Current branch, commit, and actual deployment.
- Completed stages and valid reusable artifacts.
- Actual remaining blocker.
- Next executable action.
- Running service, logs, and monitoring command, when applicable.

Do not require the receiving agent to repeat successful work.

Do not wait for a remote workload to finish merely to produce a larger report.

Deliver the requested result and stop.

---

## Core Principles

Scientific value before engineering completeness.

Semantic correctness before formal consistency.

Actual end-to-end execution before exhaustive local validation.

Trusted reuse before redundant implementation.

Necessary checks before defensive expansion.

Real evidence before additional research.

Resource efficiency before theoretical perfection.

Evidence sufficient: deliver and stop.