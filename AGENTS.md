# MMD Project Guidance

## 1. Project Scope and Instruction Priority

- Treat this repository as an independent multimodal object detection research and competition project.
- Follow current user instructions, repository-specific guidance, frozen experiment contracts, and verified repository state.
- Treat global Codex memories as contextual references, not project instructions.
- Use only memories relevant to MMD and explicitly applicable cross-project user preferences.
- Ignore project-specific requirements from unrelated repositories, including Imprint.
- When memories conflict with current project instructions or verified repository state, prioritize current project instructions and actual repository state.
- Do not treat historical reports, previous agent conclusions, or remembered implementation details as substitutes for inspecting current code.

## 2. Repository and Artifact Management

- Preserve the official baseline history and keep `upstream` pointed at `Hongyao-Chen/MMD_baseline`.
- Make project changes on the personal `origin` repository.
- Keep competition data, checkpoints, run outputs, caches, credentials, and local environments out of Git.
- Extend `.gitignore` when a new local artifact type appears.
- Small reproducibility receipts, experiment manifests, research reports, configuration contracts, and necessary evidence may be committed.
- Do not commit large archives, model weights, prediction caches, or raw training logs.
- Never overwrite, discard, reset, or clean another user's uncommitted changes.
- Inspect the actual working tree before editing, switching branches, merging, or deploying.
- Use isolated worktrees or uniquely named deployment directories when the main working tree contains unrelated modifications.
- Keep research implementation on the appropriate research branch and synchronize approved research reports and small evidence receipts to `main`.
- Do not merge an entire research branch merely to publish documentation.
- Never force-push or rewrite shared history without explicit authorization.

## 3. Minimal Sufficient Engineering

- Keep changes focused on the requested task.
- Prefer the smallest implementation that satisfies the actual contract.
- Reuse existing training, inference, scoring, deployment, and checkpoint infrastructure.
- Do not introduce unnecessary abstractions, fallback systems, compatibility layers, configuration frameworks, or duplicate implementations.
- Trust verified internal contracts; validate boundaries where data, state, or implementation ownership changes.
- Prefer root-cause fixes over symptom suppression.
- Fail fast when a required contract is violated.
- Never silently swallow exceptions, replace invalid values, or continue with partially initialized components.
- Once sufficient evidence exists to implement a fix, proceed with implementation. Do not repeatedly perform broad preliminary investigations.
- Investigate additional details during implementation only when they materially affect correctness.
- Do not pursue theoretical completeness at the expense of delivering a usable result.
- Distinguish blocking correctness problems from optional improvements.
- When a bounded task reaches its stopping condition, deliver the result rather than expanding the task.

## 4. Research Efficiency and Authorization

- Treat GPU time, CPU time, wall-clock time, agent tokens, and remaining competition time as limited resources.
- Do not download datasets, install dependencies, start training, or initiate new compute-intensive experiments unless authorized by the user.
- Permission to run engineering admission tests does not authorize formal training.
- Permission to train one model does not authorize another model or additional research arms.
- Permission to repair a pipeline does not authorize changing its scientific design.
- Respect explicit time budgets, GPU budgets, attempt limits, and stopping conditions.
- Do not repeatedly rerun successful admission stages after fixing an unrelated downstream problem.
- Reuse valid checkpoints, caches, and intermediate artifacts whenever their identity and contracts remain valid.
- If an export fails, fix the export and reuse the existing checkpoint; do not retrain the model.
- If a comparison script fails, determine whether the failure belongs to the model or the comparison script before repeating computation.
- Do not turn a narrow engineering defect into a new research project.
- Convert unresolved research uncertainty into a bounded, falsifiable experiment.
- Do not continue literature review after enough evidence exists to make the next engineering or research decision.
- Engineering failure is not a negative scientific result.
- Stop unproductive research routes when their predefined evidence threshold is not met.
- Do not reopen closed research directions without materially new evidence or user authorization.

## 5. Execution Environment and Deployment Identity

- Never assume the local Mac repository, remote GitHub branch, and training host contain identical code.
- Before launching a workload, verify the actual executable path, deployed source version, working directory, Python environment, effective configuration, and checkpoint identity.
- A successful Git push does not prove that the training host has received or is executing the pushed implementation.
- A correct local implementation does not establish correctness of a stale remote deployment.
- Bind formal runs to the actual executed source files, relevant source hashes, effective configuration, upstream source pin, and required assets.
- Configuration identity must include resolved inherited configuration and include files, not only the top-level YAML.
- Record meaningful local modifications when executing code that differs from a committed version.
- Do not launch a workload from an old deployment directory simply because its name resembles the current experiment.
- Fail closed when a formal launch does not match its approved deployment contract.
- Never silently fall back to a different model, precision mode, configuration, checkpoint, or environment.
- Inspect actual runtime entrypoints rather than relying exclusively on documentation or previous agent reports.

### Current compute roles

- The Mac is primarily the orchestration, development, inspection, and reporting host.
- Use the designated training host for project-scale CPU computation and GPU workloads.
- Do not run substantial numerical experiments on the Mac unless explicitly authorized.
- Reuse existing verified environments instead of installing redundant dependencies or creating unnecessary environments.
- Respect current hardware availability and resource constraints; do not assume historical server specifications still apply.

## 6. Admission Tests Must Cover the Formal Execution Path

Engineering admission is intended to establish the correctness of the actual workload, not merely the correctness of a standalone test script.

- Whenever possible, use the same executable entrypoint for bounded admission tests and formal training.
- Share the actual model initialization, training-step implementation, optimizer, precision policy, scheduler, EMA, data loader, checkpoint, inference, and scoring code.
- Prefer a bounded execution mode of the formal entrypoint over a separately implemented admission trainer.
- Do not duplicate critical training logic in test-only code.
- If separate admission and formal entrypoints are unavoidable, explicitly audit their differences and establish equivalent critical behavior.
- A fix implemented only in an admission script does not count as a fix to the formal trainer.
- A successful synthetic fixture does not establish native model compatibility.
- A successful native short run does not establish complete epoch execution, formal checkpoint recovery, or end-to-end scoring.
- Tests should exercise real production functions and actual upstream components wherever practical.
- Stub only expensive or irrelevant components, and explicitly disclose what was stubbed.
- Do not construct a simulator that independently reproduces the desired behavior and then use its success as evidence that the real implementation is correct.
- When testing epoch transitions, prefer the actual formal loop, native training function, scheduler, EMA, DataLoader, and checkpoint interfaces.
- When a bug is fixed, test the real corrected path rather than an alternative implementation of the same idea.
- Do not claim formal admission if required stages remain unimplemented or unverified.

### Admission result semantics

Distinguish all of the following:

- Process launch succeeded.
- Process exited successfully.
- Individual engineering checks passed.
- Engineering admission passed.
- Formal execution path passed.
- Scientific efficacy was demonstrated.
- Production integration was validated.

These are separate claims.

- An exit code of zero does not override an explicit failed admission result.
- An `admission_passed=false` receipt must remain a failed or partial admission unless a separate, explicitly justified decision changes the acceptance contract.
- Never rewrite historical failed receipts to manufacture a successful admission.
- Preserve failed attempts and their actual causes.
- A later successful attempt must identify which previous failure it resolves.

## 7. Model Initialization and Pretrained Weights

- Verify actual pretrained weight loading before any formal training.
- Checking that a checkpoint exists, downloading it, or auditing its shape compatibility is not evidence that it initializes the trained model.
- Inspect the actual model construction and initialization order.
- Record checkpoint provenance, SHA256, architecture, source version, parameter coverage, and whether raw model or EMA weights are used.
- Explicitly enumerate all intentionally reinitialized, skipped, converted, or regenerated state entries.
- Use strict loading wherever possible.
- Unexpected missing keys, unexpected keys, shape mismatches, and unexplained dtype differences must fail closed.
- Never silently fall back to random initialization.
- Never confuse a random-initialized historical experiment with a pretrained model's capability.
- Verify that subsequent solver setup, model construction, or resume logic does not overwrite loaded pretrained weights.
- Ensure optimizer parameter references belong to the actual model being trained.
- Initialize EMA from the correctly loaded model, not from an earlier random initialization.
- Record and verify initial model/EMA equivalence when required.
- When starting a fresh optimizer from EMA weights, do not attach stale optimizer moments belonging to a different raw-model state.
- Distinguish fresh initialization from checkpoint recovery.
- Resume must restore the approved checkpoint rather than rerunning pretrained initialization.
- Verify the competition eligibility of external pretrained assets. Public availability, upstream licensing, and competition authorization are separate matters.

## 8. Numerical Correctness, AMP, and Fail-Fast Training

- Precision is part of the experiment contract.
- Use the precision mode that passed the relevant admission.
- Never leave an unsafe or previously failed precision mode as the effective formal default.
- If BF16 passed and FP16 failed, the formal entrypoint must explicitly enforce BF16 unless a new precision experiment is authorized.
- Verify actual autocast dtype, GradScaler state, and criterion dtype in the real execution path.
- Disabling GradScaler must not unintentionally disable required autocast behavior.
- Loss computations requiring FP32 must actually execute with the intended floating-point dtype.
- Preserve autograd when promoting floating-point tensors to FP32.
- Do not convert integer labels, indices, or boolean masks into floating-point tensors indiscriminately.
- Check nested auxiliary, denoising, teacher, and distribution-regression outputs where applicable.

### Non-finite protection

- Check relevant predictions, raw loss components, total loss, and gradients before parameter updates.
- Do not rely on finite loss alone to establish finite gradients.
- Do not rely on GradScaler to protect an unscaled BF16 training path.
- Gradient clipping must reject invalid gradients rather than silently propagate them.
- A numerical exception must occur before unsafe optimizer or EMA updates.
- If a batch is rejected for non-finite gradients, it must not silently advance optimizer state, EMA state, scheduler state, or successful-update counters.
- Do not use `nan_to_num`, clamping, loss replacement, or exception suppression to conceal numerical faults.
- Audit upstream sanitization that may replace invalid raw losses before external checks can observe them.
- Preserve intentional non-finite constants, such as valid masked anchor support values, when their semantics require them.
- Distinguish legitimate positive/negative infinity masks from unexpected NaN or infinity in actual predictions, losses, gradients, or parameters.
- Compare non-finite masks explicitly. Do not compute `Inf - Inf` and misinterpret the resulting NaN as model divergence.
- Do not weaken numerical tolerances simply to make a failing test pass.
- Establish the cause of a failed comparison before modifying its acceptance logic.

## 9. Optimizer, Scheduler, EMA, and Update Accounting

- Verify that every intended trainable parameter belongs to exactly one optimizer group.
- Reject missing, duplicate, foreign, or incorrectly frozen parameters.
- Verify weight decay exclusions, parameter-group learning rates, and newly initialized head treatment.
- Inspect actual optimizer and scheduler call order rather than relying on nominal configuration values.
- Explicitly verify initial learning rates and the first relevant updates of warmup.
- A scheduler configured for a certain number of updates does not prove that those updates occurred.
- Distinguish batch attempts, optimizer calls, skipped steps, zero-LR steps, effective parameter updates, and EMA updates.
- Do not report planned batch count as the number of effective parameter updates without evidence.
- Check whether zero-LR optimizer calls still change momentum or other optimizer state.
- Verify EMA initialization, update count, decay, warmup, and behavior on skipped or rejected steps.
- Do not update EMA after a rejected or skipped optimizer operation unless that behavior is explicitly part of the approved contract.
- Preserve the approved optimizer, scheduler, EMA, and training-budget semantics when repairing unrelated code.
- Validate actual loader length and accumulation behavior against the planned optimizer-update budget.

## 10. Checkpointing and Recovery

- Recovery is a training-state contract, not merely a successful `load_state_dict` call.
- Save all state required by the promised recovery scope:
  - Model parameters and buffers.
  - EMA parameters, buffers, and update count.
  - Optimizer state.
  - Scheduler and warmup state.
  - GradScaler state when applicable.
  - Epoch, global step, and relevant update counters.
  - Python, NumPy, Torch CPU, and Torch CUDA RNG state.
  - Sampler state, sample cursor, and stateful augmentation information when required.
  - Experiment identity, effective configuration, and required cache identities.
- Explicitly distinguish epoch-boundary recovery from arbitrary mid-epoch recovery.
- Do not claim exact mid-epoch recovery when worker, sampler, augmentation, or sample-cursor state is not recoverable.
- Check whether model initialization, profiling, diagnostic evaluation, statistics collection, or loader construction consumes RNG after restoration.
- Restore RNG at the correct boundary relative to such operations.
- Avoid reusing mutable in-memory checkpoint objects across supposedly independent replay experiments.
- Reload independent checkpoint copies when optimizer state may share tensor references.
- Verify that recovery does not repeat or omit completed updates.
- Check fresh-start and resume paths separately.
- Save recoverable Last checkpoints throughout the entire formal training run, including the final epochs.
- Use atomic checkpoint replacement on the same filesystem where practical.
- A failed or interrupted save must not destroy the previous recoverable checkpoint.
- Keep output directories unique and refuse accidental checkpoint overwrite or cross-run recovery.

### Fixed Final and stage transitions

- Prefer a predeclared fixed Final EMA for controlled research comparisons unless the approved experiment explicitly requires another selection strategy.
- Do not silently replace Final with Best.
- Upstream training code may reload Best checkpoints at augmentation-stage transitions.
- Inspect the actual upstream loop for hidden model, optimizer, EMA, scheduler, RNG, or epoch-state rollback.
- An augmentation transition does not automatically authorize a checkpoint rollback.
- For a fixed-Final experiment, preserve continuous training across stage transitions.
- If Best rollback is intentionally retained, explicitly record its source epoch, state semantics, selection dataset, scheduler behavior, and recovery behavior.
- Ensure restart cannot repeat a completed stage transition or reload an unintended historical checkpoint.
- Disclose any deliberate departure from an upstream training recipe.

### Numerical reproducibility

- Do not equate non-bit-identical GPU backward execution with missing recovery state.
- Localize differences across restored state, forward outputs, loss, gradients, optimizer updates, and EMA updates.
- Quantify absolute and relative differences using appropriate metrics and explicit non-finite handling.
- Do not attribute differences to a specific CUDA kernel without direct evidence.
- Exact recovery of required state and bounded numerical nondeterminism are separate questions.
- Do not spend unbounded GPU time investigating harmless numerical nondeterminism after the relevant engineering decision is supported.

## 11. Multimodal Data and Augmentation Contracts

- Read relevant data, model, and training code before changing multimodal behavior.
- Keep RGB, infrared, and depth channel order consistent across dataset loading, model configuration, training, inference, and export.
- Verify actual image identities and modality pairing.
- Never assume matching filenames alone guarantee matching content or correct modality order.
- Synchronize geometric transforms across modalities and corresponding annotations.
- Audit Mosaic, MixUp, CopyBlend, cropping, resizing, letterboxing, and horizontal flipping when they are enabled.
- Apply photometric transformations according to the approved modality-specific contract.
- Preserve normalization, dtype, channel semantics, and valid input ranges.
- Verify actual training and validation split identities.
- Do not regenerate a frozen dataset split merely for convenience.
- Treat scene overlap and related-image overlap as distinct from exact filename overlap.
- Do not silently drop, duplicate, or substitute samples.
- Explicitly verify loader length, batch size, drop-last behavior, sampler behavior, and update budget.

## 12. Coordinate, Class, Inference, and Scoring Contracts

- Coordinates and class identity are critical interfaces, not incidental formatting details.
- Explicitly document and verify each interface's bounding-box convention:
  - `xyxy`.
  - Top-left `xywh`.
  - Center-based `cxcywh`.
  - Normalized coordinates.
  - Input-image pixel coordinates.
  - Original-image pixel coordinates.
- Explicitly verify whether image-size metadata is `[width, height]` or `[height, width]`.
- Do not infer original-image coordinate correctness from square-input tests.
- Include non-square images with different aspect ratios in coordinate-sensitive tests.
- Independently verify original dimensions and expected box coordinates rather than making the implementation and reference share the same unchecked assumption.
- Include positive controls with known expected outputs and negative controls capable of detecting width/height or coordinate-order errors.
- Verify clipping, normalization, inverse transforms, class mapping, image IDs, and filename mapping.
- Preserve raw candidate identity and distinguish queries from query-class rows.
- Verify Top-K selection, class expansion order, confidence semantics, NMS, and final candidate limits.
- Do not accidentally count multiple class rows of the same native query as independent instances when the research contract requires unique instances.
- Keep candidate generation, native postprocessing, unified scoring, and production fusion contracts distinct.

### Scoring validation

- A scoring process exiting successfully does not prove its coordinate or class correctness.
- An all-zero AP result may validate execution plumbing but cannot demonstrate sensitivity to correct predictions.
- A GT-as-prediction scorer unit test does not establish correctness of an untested detector-to-scorer adapter.
- Where a new adapter is introduced, test known boxes and classes through the actual adapter and unified scorer.
- Verify that incorrect-coordinate and incorrect-class negative controls behave differently.
- A small-subset export is engineering evidence only, not a formal model-performance result.
- Do not compare results generated with different NMS, Top-K, confidence, or candidate-budget policies as though they were directly equivalent.
- Apply the frozen experiment-specific inference and scoring protocol. The common MMD protocol uses class-aware NMS IoU 0.70, confidence threshold 0.001, and at most 100 final boxes unless an explicitly approved stage requires raw candidates or another policy.
- Preserve raw Top-K candidates separately when needed for fusion research.
- Bind full validation exports to the intended checkpoint, complete image manifest, unique image IDs, class order, and actual scoring implementation.
- Do not introduce an alternative postprocessing implementation merely to make an independent comparison pass.
- When native and independent implementations disagree, determine which implementation violates the contract using external facts and known expected outputs.

## 13. Scientific Validity and Evaluation Discipline

- Never use Test1000 to select models, tune thresholds, choose fusion weights, optimize losses, or make research decisions.
- Do not inspect Test1000 outside explicitly authorized production inference.
- Keep training, validation, and test roles distinct.
- Do not use H600 labels, teacher targets, or H600-derived instance masks as training supervision unless the user explicitly approves a different legal training contract.
- Full-data-trained production parents must not be treated as independent H600 evaluation teachers.
- Preserve frozen Train1400/H600 identities.
- Disclose prior H600 selection, repeated evaluation, Best checkpoint selection, and scene-overlap limitations.
- Do not claim that an internally held-out subset is independent if the initialization model has already been trained on it.
- Use matched controls with the same initialization, optimizer, augmentation, data order, seed policy, effective batch, update budget, precision, EMA lifecycle, and scoring rules.
- Change only the intended research variable in a controlled experiment.
- Do not give an experimental arm extra training and attribute the resulting gain exclusively to the proposed mechanism.
- Do not assume a short-screening run can be continued into a longer formal experiment if its scheduler or training contract differs.
- Freeze primary evaluation criteria before training.
- Prefer fixed Final evaluation for causal comparisons.
- Keep diagnostic metrics separate from actual primary performance metrics.
- GT-wise geometric coverage is not one-to-one recall, AP, or a direct AP upper bound.
- Verify conditional and unconditional denominators before interpreting opportunity counts.
- Do not confuse absolute counts with rates when population sizes differ.
- Report absolute percentage-point changes correctly.
- Do not claim online improvement from validation-only experiments.
- Do not accumulate small validation gains arithmetically into an expected leaderboard result.
- A weak positive result with substantial uncertainty is not proof of a robust gain.
- Do not use architecture names alone as evidence of error independence or ensemble diversity.

### Fixed-pool integration

- Evaluate new models against the current relevant frozen strong pool, not an obsolete weak baseline.
- Preserve approved primary and secondary pool identities.
- Distinguish adding a new model from replacing a fixed-weight model slot.
- When testing a model replacement, preserve the total weight and remaining members unless the experimental contract explicitly permits changes.
- Do not refit fusion heads, sweep weights, or change thresholds merely to rescue a negative experiment.
- Report individual model quality and fixed-pool marginal contribution separately.
- A stronger individual model is not automatically a useful ensemble member.

## 14. Knowledge Distillation and Cached Teacher Assets

- Distillation is a scientific and engineering contract, not simply a collection of teacher predictions.
- Verify actual teacher architecture, source pin, checkpoint SHA, raw/EMA identity, Final/Best identity, and training-data provenance.
- Never identify a teacher family solely by its command-line argument position, filename, or caller-provided label.
- Bind teacher-family identity to verified export provenance and actual model assets.
- Reject duplicate or swapped teacher assets when the contract requires distinct families.
- Passing the same cache twice must never manufacture multi-family consensus.
- Multiple views or checkpoints of the same family do not automatically constitute independent teacher families.
- Do not use student-derived models as independent teachers when excluded by the protocol.
- Do not treat H600 prediction caches as Train1400 supervision.
- A teacher trained on Train1400 is not evidence that a complete Train1400 teacher cache exists.
- Verify complete dataset coverage, unique image identity, class order, annotation identity, view identity, and cache integrity.
- Distinguish logits, sigmoid probabilities, softmax distributions, objectness, quality scores, and postprocessed confidence.
- Do not reconstruct missing class responses from sparse Top-K rows and present them as true complete responses.
- Preserve native query or instance identity where required.
- Ensure teacher and student inputs obey the intended shared-view contract.
- Geometrically transforming a teacher box does not prove that the teacher's original classification response is valid for a different augmented image.
- Cache separate real teacher responses for distinct views when exact response alignment is required.
- Stream or shard large caches and image arrays. Do not extend a small all-in-memory fixture to the full training dataset without checking memory costs.
- Fail closed on missing, duplicated, inconsistent, or corrupt cache entries.

### Distillation implementation

- Verify GT identity bridging and per-image matching.
- Enforce the approved one-to-one matching and unique-query constraints.
- Apply family voting and consensus thresholds exactly as specified.
- Preserve native supervised losses unless the approved experiment intentionally changes them.
- Verify teacher detachment, loss direction, normalization dimensions, gradient signs, and empty-target handling.
- Do not amplify sparse accepted instances by accidentally changing the loss denominator.
- A box-space gradient agreement constraint is not a guarantee of parameter-space agreement.
- Do not claim complete gradient safety from one head, one image, or one proxy loss.
- Diagnostic gradient checks must not contaminate the real training backward pass.
- Gradient diagnostics should cover the components relevant to the actual mechanism; a classification-only diagnostic may miss valid geometry-only learning.
- Audit full-dataset supervision coverage before authorizing expensive training.
- Freeze coverage gates before evaluating them; do not lower thresholds merely to rescue the proposed method.
- Require a complete cache-to-training-to-export-to-scoring pipeline before describing a distillation experiment as formally executable.

## 15. Architecture and Activation Research

- Inspect actual architecture and runtime operator placement before proposing activation or structural changes.
- Do not assume a configuration field changes every operator with a similar name.
- Verify hooks observe the intended module, tensor layout, and execution path.
- Avoid deterministic flattened-stride sampling that accidentally selects only a subset of channels.
- Use appropriate full-tensor statistics or correctly randomized sampling.
- Distinguish local analytic derivatives from actual task-loss gradients.
- Distinguish local learnability from demonstrated performance improvement.
- A nonzero parameter gradient does not prove a mechanism improves AP.
- Two-image activation statistics and single-image gradient evidence do not establish a dataset-wide bottleneck.
- A small scalar coefficient does not guarantee a small functional perturbation; measure the perturbation relative to the original activation and downstream representation.
- Verify zero-initialized structural modifications preserve the original model's intended initial function.
- Separate initialization equivalence, gradient validity, numerical stability, and scientific efficacy.
- Do not start broad activation sweeps or architecture searches without a concrete mechanism and falsifiable research contract.

## 16. Linux Jobs and Resource Management

- Use the approved shared GPU lock for GPU workloads.
- Hold the lock across the actual GPU workload lifetime, not merely the launcher process.
- Do not start concurrent GPU jobs without explicit resource approval.
- Check available GPU memory, host memory, swap, and relevant memory pressure before substantial jobs.
- Use resource limits appropriate for actual workload requirements.
- Do not assume a tiny cached-batch admission represents full data-loader, Mosaic, checkpoint, or evaluation memory usage.
- Use systemd or another approved persistent execution mechanism for long-running jobs.
- SSH disconnection must not terminate an approved long-running workload.
- Use unique output directories and refuse accidental overwrite.
- Persist stdout, stderr, launch status, workload exit code, and experiment identity.
- Monitoring output should be compact and decision-oriented.
- Report current epoch/update, elapsed time, recent throughput, resource usage, and relevant failure state without dumping entire logs or JSON documents.
- Estimate runtime from measured workload throughput, distinguishing cached-batch measurements from full-epoch measurements.
- Include validation, data loading, checkpointing, inference, scoring, and archive overhead when estimating end-to-end wall time.
- Re-estimate long-run completion time after early real epochs.
- Do not present extrapolated runtime as measured full-run performance.

## 17. Windows Jobs Launched Over SSH

- Apply these rules to training, inference, and scoring jobs, whether run directly over SSH or launched as scheduled or detached tasks that must continue after SSH disconnects.
- Redirect the workload's stdout and stderr directly to separate log files.
- Keep Ultralytics progress bars in the logs and do not render or stream them in the interactive SSH terminal.
- Limit SSH launcher output to launch status, log paths, and the final workload exit code.
- For a detached job, return launch status and log paths immediately and persist the final workload exit code for retrieval after the job exits.
- Preserve all training, inference, and scoring parameters when implementing launch, logging, or scheduling changes.
- Explicitly handle Windows/Linux path conventions at system boundaries.
- Do not assume backslashes and forward slashes are interchangeable when paths are used as identifiers, manifest keys, or cache lookup keys.

## 18. Serial Experiments and Nightly Execution

- For approved sequential experiments, complete the following chain for each arm before starting the next:
  1. Training.
  2. Required inference or candidate export.
  3. Unified scoring.
  4. Fixed-pool evaluation when required.
  5. Result recording and artifact verification.
- Do not postpone all inference and scoring until every training arm has finished.
- Preserve experiment order, stopping conditions, and allocated budgets.
- An engineering failure must not silently advance the pipeline to a scientifically invalid subsequent stage.
- Conditional experiment branches must follow their predefined decision gates.
- Never interpret the absence of a result as a negative research finding.
- Do not silently extend training schedules or start new arms because GPU time remains available.
- Prepare interruption-safe handoff instructions when an agent or execution budget is nearly exhausted.

## 19. Experiment Records and Reproducibility

Every meaningful experiment must record the necessary information to identify and interpret its result:

- Experiment ID and scientific purpose.
- Source commit and actual deployed implementation identity.
- Upstream source pin and relevant patches.
- Effective configuration.
- Model initialization and checkpoint provenance.
- Dataset split, manifest, class order, and input-view identity.
- Precision, optimizer, scheduler, EMA, and update budget.
- Relevant execution environment.
- Actual successful updates and training completion status.
- Workload exit code.
- Model, prediction, cache, and archive identities where applicable.
- Scoring implementation and protocol.
- Primary metrics and diagnostic results.
- Resource measurements and timing.
- Known deviations, failures, limitations, and unresolved uncertainties.

Keep these records minimal but sufficient.

- Do not fabricate missing metrics, state, provenance, or successful results.
- Do not hide failed attempts.
- Do not mistake a planned configuration for a measured runtime fact.
- Do not claim a complete pipeline when only individual stages were tested.
- Keep reports consistent with machine-readable receipts.
- If historical sections describe superseded plans, clearly identify the current authoritative conclusion.

## 20. Agent Delegation and Independent Review

- Delegate small, clearly bounded tasks to luna workers when useful, with explicit ownership of files or responsibility.
- Assign independent responsibilities rather than asking multiple agents to repeat the same broad investigation.
- Give delegated tasks concrete deliverables, evidence requirements, resource limits, and stopping conditions.
- Prevent concurrent agents from modifying the same files without coordination.
- Preserve the separation between implementation, execution, and independent review when requested.
- Independent reviewers should inspect actual code, runtime entrypoints, deployment state, and machine evidence.
- Do not limit independent review to confirming the executing agent's conclusions.
- Review should actively search for integration faults and uncovered production paths.
- A review finding must include a concrete source location, trigger condition, impact, and minimal remediation where possible.
- Distinguish confirmed defects from unverified risks.
- Prioritize blocking and high-risk defects over style issues.
- After targeted fixes, perform a focused diff review rather than automatically repeating the entire original audit.
- Do not manufacture findings to demonstrate reviewer productivity.
- When the implementation is correct and the evidence is sufficient, recommend closure.

### Risk classifications

- P0: Blocks formal execution because of a material correctness, safety, recovery, data-leakage, or scientific-validity problem.
- P1: Material risk requiring a fix, explicit mitigation, or bounded verification before the relevant stage.
- P2: Non-blocking limitation, optional improvement, or residual uncertainty.

Do not delay an otherwise valid experiment merely to eliminate unrelated P2 items.

## 21. Delivery, Handoff, and Stopping

- Deliver usable results as soon as the requested evidence and implementation are sufficient.
- Avoid repeatedly announcing additional preliminary investigation without progressing toward implementation.
- Keep status reports concise and focused on decisions, blockers, and completed work.
- When an agent budget is nearly exhausted, prioritize preserving actual state, valid artifacts, and executable handoff instructions.
- A handoff must identify the current branch, commit, actual deployment directory, completed stages, remaining blocker, valid reusable artifacts, and next minimal action.
- Do not require the receiving agent to repeat successful work merely to reconstruct context.
- Clearly distinguish what is verified, inferred, proposed, or not yet implemented.
- State unresolved blockers and limitations explicitly.
- Do not declare formal training ready while known P0 issues remain unresolved.
- Do not treat delivery of a research report as authorization to execute its proposed experiments.
- Final formal-training authorization belongs to the user.

## 22. Core Operating Principles

Correctness before throughput.

Actual execution paths before simulated success.

Verified deployment before launch.

Real pretrained initialization before training.

Explicit contracts before silent assumptions.

Fail fast before corrupting training state.

Independent evidence before scientific claims.

Fixed controls before interpreting gains.

Reuse valid work before repeating computation.

Minimal sufficient engineering before architectural expansion.

Evidence sufficient: deliver and stop.