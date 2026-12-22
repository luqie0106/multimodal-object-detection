# MMD research and competition

Our goal is trustworthy improvement in multimodal object detection under the available compute, time and competition rules. The competition endpoint is official E05 12-class mAP50–95 (`e05_competition_eval.py`). Explain what an experiment changes and which decision its evidence supports. A working implementation, a diagnostic improvement, a validation gain and an online result are different claims.

## Scope and autonomy

Follow the user's current objective, authorization and frozen experiment contract. The project guidance on `origin/main` is authoritative across branches. Check it at task start if your checkout may differ (`git show origin/main:AGENTS.md` with a current ref). Read related reports, code and artifacts as needed. A branch with older instructions can use the main versions directly without merging.

- Within scope, choose the approach, tools and useful parallel work. Use subagents as needed for independent questions unless the user limits delegation. The lead owns the design, evidence and conclusion. Keep the combined cost inside the authorized budget.
- Challenge assumptions against real evidence. Reuse valid work. When a route fails or becomes uneconomical, pursue other useful parts of the objective. Honor user-defined limits and stopping conditions. Explain any material blocker, what remains valid and the cheapest useful continuation.
- Authorization is specific to the work. Get approval for dataset downloads, dependency installation, new training or expansion of intensive computation unless already covered. Act on approved conditions when met. A pipeline repair preserves the scientific design. A screening run grants no implicit extension, production or submission rights.
- Protect live jobs, shared locks, quotas, disk space and existing outputs. Use the designated compute host for substantial workloads. Preserve source snapshots used by running jobs. Verify the actual deployment before relying on it.

## Scientific and competition boundaries

- Preserve frozen Train1400/H600 membership, class order, modality identity, pairing and synchronized geometry. Keep evaluation labels and teacher responses out of supervision. Respect any additional scene or fold isolation in the contract.
- Keep Test1000 confidential. Access it only for authorized offline production inference. No training, pseudo-labeling, manual labeling, manual prediction edits, per-image or per-object intervention, or external training or inference APIs. Use only competition-eligible data and models.
- Keep Test1000 and leaderboard feedback out of scientific selection, tuning and independent validation claims. **Production exception** — with explicit user authorization and organizer permission, aggregate leaderboard scores may guide global submission recipes, including thresholds, fusion, model combinations, TTA and geometric refinement. Freeze each recipe before execution. Preserve earlier submissions, identities and scores. Report this as competition optimization.
- Hold non-treatment variables and scoring rules fixed in controlled experiments. Disclose differences, uncertainty and selection bias. Separate single-model quality from contribution to the relevant frozen pool, and addition from replacement. Coverage, oracle opportunities and gradients can explain a mechanism. Claims about actual gains require the corresponding scored outputs.
- Preserve failures and valid artifacts. Report engineering failures separately from scientific negatives. Resume from the affected stage. A check should address a concrete risk to validity, execution, safety or artifact integrity. Correct an invalid check at its source.

## Working agreement

Choose the least costly evidence that answers the question. Verify changed interfaces on the real path where feasible. Match engineering and review depth to the consequences of failure. Avoid duplicate audits, unnecessary scaffolding and arbitrary gates.

For training, specialized supervision, remote runs or formal evaluation, consult the relevant section of [experiment notes](docs/MMD_experiment_practice.md) on `origin/main`. On a branch without this file use `git show origin/main:docs/MMD_experiment_practice.md`. Routine tasks need no further reading.

Preserve local changes and other worktrees. Keep `upstream` at `Hongyao-Chen/MMD_baseline` and use personal `origin` for project delivery. Keep implementation on the agreed branch and publish only approved material to main. Do not rewrite shared history without authorization. Exclude private data, weights, large caches, raw logs, local environments and credentials from Git.

Deliver the requested result with enough evidence to verify it. Identify material limitations and any incomplete work. If handing off, give the actual revision, reusable artifacts, running job or failure, and next action. Keep task-specific recipes, logs and temporary limits in their own records.
